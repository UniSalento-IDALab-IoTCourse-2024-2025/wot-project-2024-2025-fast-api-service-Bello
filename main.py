"""
Fridge API - Versione Semplificata
Legge dati da CSV e li pubblica su MQTT simulando uno stream real-time.
"""

import json
import time
import threading
import pandas as pd
import torch
import numpy as np
import torch.nn as nn
import pickle
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import paho.mqtt.client as mqtt


# =============================================================================
# LSTM AUTOENCODER (per anomaly detection)
# =============================================================================

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size=16, latent_size=8):
        super(LSTMAutoencoder, self).__init__()
        self.encoder = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                               num_layers=1, batch_first=True)
        self.fc_latent = nn.Linear(hidden_size, latent_size)
        self.fc_hidden = nn.Linear(latent_size, hidden_size)
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=n_features,
                               num_layers=1, batch_first=True)

    def forward(self, x):
        out_enc, (h, c) = self.encoder(x)
        z = self.fc_latent(out_enc[:, -1, :])
        h_dec = self.fc_hidden(z)
        h_dec = h_dec.unsqueeze(1)
        h_dec = h_dec.repeat(1, x.size(1), 1)
        out_dec, _ = self.decoder(h_dec)
        return out_dec


class AnomalyDetector:
    """Rileva anomalie in real-time usando LSTM Autoencoder"""

    FEATURES = [
        'T_amb', 'T_set', 'T_cab_meas', 'T_evap_sat', 'T_cond_sat',
        'P_suc_bar', 'P_dis_bar', 'N_comp_Hz', 'SH_K', 'P_comp_W',
        'Q_evap_W', 'COP', 'door_open', 'defrost_on', 'valve_open'
    ]

    def __init__(self, model_path: str, scaler_path: str = None, threshold: float = 0.05,
                 window_size: int = 30, device: str = "cpu"):
        self.model_path = model_path
        self.threshold = threshold
        self.window_size = window_size
        self.device = torch.device(device)

        # Carica il modello
        try:
            self.model = LSTMAutoencoder(n_features=len(self.FEATURES))
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"✅ Modello autoencoder caricato da {model_path}")
        except Exception as e:
            print(f"❌ Errore caricamento modello: {e}")
            self.model = None

        # Carica lo scaler
        self.scaler = None
        if scaler_path:
            try:
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"✅ Scaler caricato da {scaler_path}")
            except Exception as e:
                print(f"⚠️  Errore caricamento scaler: {e}")
                self.scaler = None

        self.data_buffer = []
        self.anomaly_counter = 0
        self.normal_counter = 0
        self.anomaly_detected = False
        self.anomaly_threshold = 20
        self.normal_threshold = 20

    def extract_features(self, data_dict: dict) -> Optional[np.ndarray]:
        """Estrae le 15 features dal messaggio MQTT"""
        try:
            features = []
            missing = []
            for feat in self.FEATURES:
                if feat in data_dict:
                    try:
                        features.append(float(data_dict[feat]))
                    except (ValueError, TypeError) as e:
                        print(f"⚠️  Feature {feat} non convertibile: {data_dict[feat]} ({e})")
                        missing.append(feat)
                else:
                    missing.append(feat)

            if missing:
                print(f"❌ Feature mancanti: {missing}")
                return None

            # Converti a DataFrame con i nomi delle features (così lo scaler non protesta)
            if self.scaler:
                features_df = pd.DataFrame([features], columns=self.FEATURES)
                try:
                    features_scaled = self.scaler.transform(features_df)
                    return features_scaled[0].astype(np.float32)
                except Exception as e:
                    print(f"⚠️  Errore normalizzazione: {e}")
                    return np.array(features, dtype=np.float32)
            else:
                return np.array(features, dtype=np.float32)

        except Exception as e:
            print(f"❌ Errore extract_features: {e}")
            import traceback
            traceback.print_exc()
            return None

    def process_message(self, message: dict) -> dict:
        """Processa un messaggio MQTT e rileva anomalie"""
        if self.model is None:
            return {'error': 'Modello non caricato'}

        features = self.extract_features(message)
        if features is None:
            return {'error': 'Feature extraction failed'}

        self.data_buffer.append(features)

        result = {
            'row_index': message.get('row_index', -1),
            'reconstruction_error': None,
            'is_anomaly': None,
            'anomaly_counter': self.anomaly_counter,
            'normal_counter': self.normal_counter,
            'anomaly_detected': self.anomaly_detected,
            'message': None
        }

        # Non abbiamo ancora una finestra completa
        if len(self.data_buffer) < self.window_size:
            return result

        # Sliding window: rimuovi il dato più vecchio
        self.data_buffer.pop(0)

        try:
            # Passa all'autoencoder
            window_array = np.array(self.data_buffer, dtype=np.float32)
            window_tensor = torch.tensor(window_array).unsqueeze(0).to(self.device)

            with torch.no_grad():
                reconstruction = self.model(window_tensor)

            mse = ((reconstruction - window_tensor) ** 2).mean(dim=(1, 2))
            reconstruction_error = mse.item()
        except Exception as e:
            print(f"❌ Errore forward pass: {e}")
            import traceback
            traceback.print_exc()
            return {'error': f'Forward pass failed: {e}'}

        result['reconstruction_error'] = reconstruction_error
        is_anomaly = 1 if reconstruction_error > self.threshold else 0
        result['is_anomaly'] = is_anomaly

        # SMOOTHING: evita falsi positivi
        if is_anomaly == 1:
            self.anomaly_counter += 1
            self.normal_counter = 0

            if self.anomaly_counter > self.anomaly_threshold and not self.anomaly_detected:
                self.anomaly_detected = True
                result['message'] = f"🚨 Ho rilevato un'anomalia! (counter: {self.anomaly_counter})"
                print(result['message'])
        else:
            self.normal_counter += 1
            self.anomaly_counter = 0

            if self.normal_counter > self.normal_threshold and self.anomaly_detected:
                self.anomaly_detected = False
                result['message'] = f"✅ E' tutto normale! (counter: {self.normal_counter})"
                print(result['message'])

        result['anomaly_counter'] = self.anomaly_counter
        result['normal_counter'] = self.normal_counter
        result['anomaly_detected'] = self.anomaly_detected

        return result

    def reset(self):
        """Azzera il rilevatore"""
        self.data_buffer = []
        self.anomaly_counter = 0
        self.normal_counter = 0
        self.anomaly_detected = False
        print("🔄 Anomaly Detector azzerato")

# =============================================================================
# CONFIGURAZIONE
# =============================================================================


import os

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
DATASETS_DIR = Path("datasets")
STREAM_INTERVAL = 1.0  # secondi tra un messaggio e l'altro

# === CONFIGURAZIONE ANOMALY DETECTOR ===
MODEL_PATH = os.getenv("MODEL_PATH", "autoencoder_model/best_lstm_autoencoder.pt")
SCALER_PATH = os.getenv("SCALER_PATH", "autoencoder_model/scaler_training.pkl")
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", "0.05"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️  Device: {DEVICE}")


# =============================================================================
# STARTUP / SHUTDOWN (con @app.lifespan)
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestisce il ciclo di vita dell'applicazione.
    Codice prima di yield: STARTUP
    Codice dopo yield: SHUTDOWN
    """
    # =============== STARTUP ===============
    print("🚀 Avvio applicazione...")
    connect_mqtt()
    print("✅ Applicazione pronta!")

    yield  # ← L'app gira qui!

    # =============== SHUTDOWN ===============
    print("🛑 Chiusura applicazione...")
    streamer.stop()
    disconnect_mqtt()
    print("✅ Applicazione chiusa correttamente!")


# Assegna il lifespan all'app
app = FastAPI(
    title="Fridge API (Semplificata)",
    description="Legge CSV e pubblica su MQTT",
    version="1.0.0",
    lifespan=lifespan
)


# =============================================================================
# MQTT CLIENT (globale)
# =============================================================================

mqtt_client: Optional[mqtt.Client] = None
mqtt_connected = False

# =============================================================================
# ANOMALY DETECTOR (globale)
# =============================================================================

anomaly_detector: Optional[AnomalyDetector] = None


def connect_mqtt():
    """Connette al broker MQTT."""
    global mqtt_client, mqtt_connected

    if mqtt_connected:
        return True

    try:
        mqtt_client = mqtt.Client(client_id="fridge-api-simple")
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
        mqtt_client.loop_start()
        mqtt_connected = True
        print(f"✅ MQTT connesso a {MQTT_BROKER}:{MQTT_PORT}")
        return True
    except Exception as e:
        print(f"❌ Errore connessione MQTT: {e}")
        return False


def disconnect_mqtt():
    """Disconnette dal broker MQTT."""
    global mqtt_client, mqtt_connected

    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        mqtt_connected = False


def publish_message(topic: str, data: dict):
    if mqtt_client and mqtt_connected:
        payload = json.dumps(data)
        print(f"📡 Publishing to {topic}...")
        result = mqtt_client.publish(topic, payload)
        print(f"📡 Publish result: {result.rc}")


# =============================================================================
# STREAMER (legge CSV e pubblica)
# =============================================================================

class DataStreamer:
    """Legge un CSV riga per riga e pubblica su MQTT."""

    def __init__(self):
        self.running = False
        self.vehicle_name: Optional[str] = None
        self.current_row = 0
        self.total_rows = 0
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.df: Optional[pd.DataFrame] = None

    def start(self, vehicle_name: str) -> dict:
        """Avvia lo streaming per un veicolo."""

        # Verifica se già in esecuzione
        if self.running:
            return {
                "success": False,
                "message": f"Stream già attivo per {self.vehicle_name}. Fermalo prima."
            }

        # Verifica connessione MQTT
        if not mqtt_connected:
            if not connect_mqtt():
                return {
                    "success": False,
                    "message": "Impossibile connettersi al broker MQTT"
                }

        # Carica il dataset
        #csv_path = DATASETS_DIR / f"{vehicle_name}.csv"
        csv_path = DATASETS_DIR / f"stream_fridge_fault_timeseries_dataset.csv"
        if not csv_path.exists():
            return {
                "success": False,
                "message": f"Dataset non trovato: {csv_path}"
            }

        try:
            self.df = pd.read_csv(csv_path)
            self.total_rows = len(self.df)
        except Exception as e:
            return {
                "success": False,
                "message": f"Errore lettura CSV: {e}"
            }

        # ===== INIZIALIZZA ANOMALY DETECTOR =====
        global anomaly_detector
        try:
            anomaly_detector = AnomalyDetector(
                model_path=MODEL_PATH,
                scaler_path=SCALER_PATH,
                threshold=ANOMALY_THRESHOLD,
                window_size=30,
                device=DEVICE
            )
        except Exception as e:
            print(f"⚠️  Anomaly detector non inizializzato: {e}")
            anomaly_detector = None

        # Avvia thread
        self.vehicle_name = vehicle_name
        self.current_row = 0
        self.running = True
        self.stop_event.clear()

        self.thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.thread.start()

        return {
            "success": True,
            "message": f"Stream avviato per {vehicle_name}",
            "total_rows": self.total_rows,
            "anomaly_detector": "enabled" if anomaly_detector else "disabled"
        }

    def stop(self) -> dict:
        """Ferma lo streaming."""

        if not self.running:
            return {
                "success": False,
                "message": "Nessuno stream attivo"
            }

        self.stop_event.set()
        self.running = False

        if self.thread:
            self.thread.join(timeout=2.0)

        vehicle = self.vehicle_name
        self.vehicle_name = None
        self.df = None

        # ===== RESET ANOMALY DETECTOR =====
        global anomaly_detector
        if anomaly_detector:
            anomaly_detector.reset()

        return {
            "success": True,
            "message": f"Stream fermato per {vehicle}"
        }

    def status(self) -> dict:
        """Restituisce lo stato corrente."""
        return {
            "running": self.running,
            "vehicle_name": self.vehicle_name,
            "current_row": self.current_row,
            "total_rows": self.total_rows,
            "progress": f"{self.current_row}/{self.total_rows}" if self.total_rows > 0 else "0/0"
        }

    def _stream_loop(self):
        """Loop principale che legge, pubblica e rileva anomalie."""

        print(f"🔄 _stream_loop() PARTITO per {self.vehicle_name}")
        print(f"   Total rows: {self.total_rows}")
        print(f"   DataFrame shape: {self.df.shape}")
        print(f"   DataFrame columns: {list(self.df.columns)[:5]}... ({len(self.df.columns)} total)")

        topic = f"fridge/{self.vehicle_name}/telemetry"
        anomaly_topic = f"fridge/{self.vehicle_name}/anomalies"

        while not self.stop_event.is_set() and self.current_row < self.total_rows:
            # Leggi riga corrente
            row = self.df.iloc[self.current_row].to_dict()
            # Converti NaN in None
            row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}

            if self.current_row == 0:
                print(f"   ✅ Loop iniziato, leggo riga 0")
                print(f"   Primo valore T_amb: {row.get('T_amb', 'MANCANTE')}")

            # Aggiungi metadata
            row["vehicle_name"] = self.vehicle_name
            row["timestamp"] = datetime.now().isoformat()
            row["row_index"] = self.current_row
            row["stream_status"] = "running"

            # Pubblica su MQTT il dato grezzo
            publish_message(topic, row)

            # ===== ANOMALY DETECTION =====
            if anomaly_detector:
                try:
                    anomaly_result = anomaly_detector.process_message(row)

                    # Debug: mostra errori
                    if 'error' in anomaly_result:
                        print(f"⚠️  Anomaly error: {anomaly_result['error']}")

                    # Se abbiamo un risultato valido (window completa)
                    if anomaly_result.get('reconstruction_error') is not None:
                        mse = anomaly_result['reconstruction_error']
                        is_anom = anomaly_result['is_anomaly']
                        anom_cnt = anomaly_result['anomaly_counter']
                        norm_cnt = anomaly_result['normal_counter']
                        anom_detected = anomaly_result['anomaly_detected']

                        # Debug ogni 100 righe
                        if self.current_row % 100 == 0:
                            print(f"   DEBUG: MSE={mse:.6f}, is_anomaly={is_anom}, " +
                                  f"anom_cnt={anom_cnt}, norm_cnt={norm_cnt}, detected={anom_detected}")

                        anomaly_message = {
                            "vehicle_name": self.vehicle_name,
                            "timestamp": datetime.now().isoformat(),
                            "row_index": self.current_row,
                            "reconstruction_error": mse,
                            "is_anomaly": is_anom,
                            "anomaly_counter": anom_cnt,
                            "normal_counter": norm_cnt,
                            "anomaly_detected": anom_detected
                        }

                        # Pubblica il risultato su MQTT
                        publish_message(anomaly_topic, anomaly_message)

                        # Print dettagliato
                        if anomaly_result.get('message'):
                            print(anomaly_result['message'])
                    else:
                        # Buffer non completo ancora
                        if self.current_row % 100 == 0:
                            buffer_len = len(anomaly_detector.data_buffer)
                            print(f"   DEBUG: Buffer={buffer_len}/30 (ancora accumulando)")

                except Exception as e:
                    print(f"❌ Errore in anomaly detection: {e}")
                    import traceback
                    traceback.print_exc()

            print(f"📤 [{self.vehicle_name}] Riga {self.current_row + 1}/{self.total_rows}")

            self.current_row += 1
            time.sleep(STREAM_INTERVAL)

            # ✅ NUOVO: Fine dataset → Invia messaggio di completamento
        if self.current_row >= self.total_rows:
            print(f"✅ [{self.vehicle_name}] Dataset completato - invio messaggio di fine stream")

            end_message = {
                "vehicle_name": self.vehicle_name,
                "timestamp": datetime.now().isoformat(),
                "stream_status": "completed",
                "total_rows": self.total_rows,
                "message": "Stream completed - all data sent"
            }

            publish_message(topic, end_message)
            self.running = False


# Istanza globale dello streamer
streamer = DataStreamer()


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/")
def root():
    """Info API."""
    return {
        "name": "Fridge API (Semplificata)",
        "endpoints": {
            "POST /stream/start/{vehicle_name}": "Avvia stream",
            "POST /stream/stop": "Ferma stream",
            "GET /stream/status": "Stato stream",
            "GET /datasets": "Lista dataset disponibili"
        }
    }


@app.post("/stream/start/{vehicle_name}")
def start_stream(vehicle_name: str):
    """
    Avvia lo stream per un veicolo.

    Il veicolo deve avere un file CSV in datasets/{vehicle_name}.csv
    """
    result = streamer.start(vehicle_name)

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])

    return result


@app.post("/stream/stop")
def stop_stream():
    """Ferma lo stream attivo."""
    result = streamer.stop()

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])

    return result


@app.get("/stream/status")
def stream_status():
    """Restituisce lo stato dello stream."""
    return streamer.status()


@app.get("/datasets")
def list_datasets():
    """Lista i dataset disponibili."""
    if not DATASETS_DIR.exists():
        return {"datasets": [], "message": "Cartella datasets/ non trovata"}

    csvs = list(DATASETS_DIR.glob("*.csv"))
    datasets = [f.stem for f in csvs]  # nome senza estensione

    return {
        "datasets": datasets,
        "count": len(datasets)
    }


@app.get("/health")
def health():
    """Health check."""
    return {
        "status": "healthy",
        "mqtt_connected": mqtt_connected
    }


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)