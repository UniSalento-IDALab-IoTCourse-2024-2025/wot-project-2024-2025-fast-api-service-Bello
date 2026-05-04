"""
Anomaly Detector Service
========================
Sottoscrive i dati telemetria da MQTT, li analizza con LSTM Autoencoder,
e pubblica i risultati delle anomalie su un topic separato.

Sottoscrive: fridge/+/telemetry
Pubblica su: fridge/{vehicle_name}/anomalies
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from typing import Optional, Dict
import paho.mqtt.client as mqtt
from datetime import datetime, timezone

# =============================================================================
# CONFIGURAZIONE
# =============================================================================

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MODEL_PATH = os.getenv("MODEL_PATH", "autoencoder_model/30_lstm_autoencoder.pt")
SCALER_PATH = os.getenv("SCALER_PATH", "autoencoder_model/scaler_training.pkl")
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", "0.016"))
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "30"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🖥️  Device: {DEVICE}")


# =============================================================================
# LSTM AUTOENCODER
# =============================================================================

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size=32, latent_size=8):
        super(LSTMAutoencoder, self).__init__()
        self.encoder = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                               num_layers=1, batch_first=True)
        self.fc_latent = nn.Linear(hidden_size, latent_size)
        self.fc_hidden = nn.Linear(latent_size, hidden_size)
        self.fc_cell = nn.Linear(latent_size, hidden_size)
        self.decoder = nn.LSTM(input_size=n_features, hidden_size=hidden_size,
                               num_layers=1, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        out_enc, (h, c) = self.encoder(x)
        h_last = h[-1]
        z = self.fc_latent(h_last)
        h_dec = self.fc_hidden(z).unsqueeze(0)
        c_dec = self.fc_cell(z).unsqueeze(0)
        batch_size, seq_len, n_feats = x.size()
        decoder_input = torch.zeros(batch_size, seq_len, n_feats, device=x.device)
        out_dec, _ = self.decoder(decoder_input, (h_dec, c_dec))
        out = self.output_layer(out_dec)
        return out


# =============================================================================
# ANOMALY DETECTOR (per singolo veicolo)
# =============================================================================

class VehicleAnomalyDetector:
    """Rileva anomalie per un singolo veicolo usando LSTM Autoencoder."""

    FEATURES = [
        'T_amb', 'T_set', 'T_cab_meas', 'T_evap_sat', 'T_cond_sat',
        'P_suc_bar', 'P_dis_bar', 'N_comp_Hz', 'SH_K', 'P_comp_W',
        'Q_evap_W', 'COP', 'door_open', 'defrost_on', 'valve_open'
    ]

    def __init__(self, model: LSTMAutoencoder, scaler, threshold: float,
                 window_size: int, device: torch.device):
        self.model = model
        self.scaler = scaler
        self.threshold = threshold
        self.window_size = window_size
        self.device = device

        # Stato per questo veicolo
        self.data_buffer = []
        self.anomaly_counter = 0
        self.normal_counter = 0
        self.anomaly_detected = False
        self.anomaly_threshold = 20
        self.normal_threshold = 20
        self.messages_processed = 0

    def extract_features(self, data_dict: dict) -> Optional[np.ndarray]:
        """Estrae le 15 features dal messaggio MQTT."""
        try:
            features = []
            missing = []
            for feat in self.FEATURES:
                if feat in data_dict:
                    try:
                        features.append(float(data_dict[feat]))
                    except (ValueError, TypeError):
                        missing.append(feat)
                else:
                    missing.append(feat)

            if missing:
                print(f"❌ Feature mancanti: {missing}")
                return None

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
            return None

    def process_message(self, message: dict) -> dict:
        """Processa un messaggio e rileva anomalie."""
        self.messages_processed += 1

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

        # Buffer non ancora pieno
        if len(self.data_buffer) < self.window_size:
            result['message'] = f"Buffer: {len(self.data_buffer)}/{self.window_size}"
            return result

        # Buffer pieno → sliding window: rimuovi il più vecchio se eccede
        if len(self.data_buffer) > self.window_size:
            self.data_buffer.pop(0)

        # Forward pass
        try:
            window_array = np.array(self.data_buffer, dtype=np.float32)
            window_tensor = torch.tensor(window_array).unsqueeze(0).to(self.device)

            with torch.no_grad():
                reconstruction = self.model(window_tensor)

            mse = ((reconstruction - window_tensor) ** 2).mean(dim=(1, 2))
            reconstruction_error = mse.item()
        except Exception as e:
            print(f"❌ Errore forward pass: {e}")
            return {'error': f'Forward pass failed: {e}'}

        result['reconstruction_error'] = reconstruction_error
        is_anomaly = 1 if reconstruction_error > self.threshold else 0
        result['is_anomaly'] = is_anomaly

        # Smoothing
        if is_anomaly == 1:
            self.anomaly_counter += 1
            self.normal_counter = 0
            if self.anomaly_counter > self.anomaly_threshold and not self.anomaly_detected:
                self.anomaly_detected = True
                result[
                    'message'] = f"🚨 Anomalia rilevata per {message.get('vehicle_name')}!"
                print(result['message'])
        else:
            self.normal_counter += 1
            self.anomaly_counter = 0
            if self.normal_counter > self.normal_threshold and self.anomaly_detected:
                self.anomaly_detected = False
                result[
                    'message'] = f"✅ Tutto normale per {message.get('vehicle_name')} (counter: {self.normal_counter})"
                print(result['message'])

        result['anomaly_counter'] = self.anomaly_counter
        result['normal_counter'] = self.normal_counter
        result['anomaly_detected'] = self.anomaly_detected

        return result

    def reset(self):
        """Azzera lo stato del detector."""
        self.data_buffer = []
        self.anomaly_counter = 0
        self.normal_counter = 0
        self.anomaly_detected = False
        self.messages_processed = 0


# =============================================================================
# ANOMALY DETECTOR SERVICE (gestisce più veicoli)
# =============================================================================

class AnomalyDetectorService:
    """
    Servizio che gestisce anomaly detection per multipli veicoli.
    Sottoscrive MQTT, analizza, pubblica risultati.
    """

    def __init__(self):
        self.model: Optional[LSTMAutoencoder] = None
        self.scaler = None
        self.device = torch.device(DEVICE)
        self.mqtt_client: Optional[mqtt.Client] = None
        self.mqtt_connected = False

        # Un detector per ogni veicolo (supporta N veicoli contemporaneamente)
        self.detectors: Dict[str, VehicleAnomalyDetector] = {}

        self.total_messages_received = 0

    def load_model(self):
        """Carica il modello autoencoder e lo scaler."""
        # Carica modello
        try:
            self.model = LSTMAutoencoder(n_features=len(VehicleAnomalyDetector.FEATURES))
            self.model.load_state_dict(torch.load(MODEL_PATH, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"✅ Modello autoencoder caricato da {MODEL_PATH}")
        except Exception as e:
            print(f"❌ Errore caricamento modello: {e}")
            self.model = None

        # Carica scaler
        try:
            with open(SCALER_PATH, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"✅ Scaler caricato da {SCALER_PATH}")
        except Exception as e:
            print(f"⚠️  Errore caricamento scaler: {e}")
            self.scaler = None

    def get_or_create_detector(self, vehicle_name: str) -> VehicleAnomalyDetector:
        """Ottiene o crea un detector per un veicolo specifico."""
        if vehicle_name not in self.detectors:
            print(f"🆕 Creazione detector per veicolo: {vehicle_name}")
            self.detectors[vehicle_name] = VehicleAnomalyDetector(
                model=self.model,
                scaler=self.scaler,
                threshold=ANOMALY_THRESHOLD,
                window_size=WINDOW_SIZE,
                device=self.device
            )
        return self.detectors[vehicle_name]

    def connect_mqtt(self):
        """Connette al broker MQTT e sottoscrive ai topic telemetria."""
        try:
            self.mqtt_client = mqtt.Client(client_id="anomaly-detector")

            # Callback
            self.mqtt_client.on_connect = self._on_connect
            self.mqtt_client.on_message = self._on_message
            self.mqtt_client.on_disconnect = self._on_disconnect

            self.mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
            self.mqtt_client.loop_start()
            self.mqtt_connected = True
            print(f"✅ MQTT connesso a {MQTT_BROKER}:{MQTT_PORT}")
            return True
        except Exception as e:
            print(f"❌ Errore connessione MQTT: {e}")
            return False

    def disconnect_mqtt(self):
        """Disconnette dal broker MQTT."""
        if self.mqtt_client:
            self.mqtt_client.loop_stop()
            self.mqtt_client.disconnect()
            self.mqtt_connected = False
            print("🔌 MQTT disconnesso")

    def _on_connect(self, client, userdata, flags, rc):
        """Callback quando si connette al broker."""
        if rc == 0:
            # Sottoscrive a TUTTI i topic telemetria (+ = qualsiasi veicolo)
            client.subscribe("fridge/+/telemetry")
            print("📡 Sottoscritto a fridge/+/telemetry")
        else:
            print(f"❌ Connessione MQTT fallita con codice: {rc}")

    def _on_disconnect(self, client, userdata, rc):
        """Callback quando si disconnette."""
        print(f"⚠️  MQTT disconnesso (rc: {rc})")
        self.mqtt_connected = False

    def _on_message(self, client, userdata, msg):
        """
        Callback per ogni messaggio MQTT ricevuto.
        Questo è il cuore del servizio: riceve telemetria, analizza, pubblica risultati.
        """
        try:
            # Parse del messaggio
            data = json.loads(msg.payload.decode())
            self.total_messages_received += 1

            # Estrai vehicle_name dal topic: fridge/{vehicle_name}/telemetry
            topic_parts = msg.topic.split("/")
            vehicle_name = topic_parts[1] if len(topic_parts) >= 2 else "unknown"

            # Controlla se lo stream è completato
            if data.get("stream_status") == "completed":
                print(f"🏁 Stream completato per {vehicle_name}")
                # Pulisci il detector per questo veicolo
                if vehicle_name in self.detectors:
                    self.detectors[vehicle_name].reset()
                    del self.detectors[vehicle_name]
                    print(f"🧹 Detector rimosso per {vehicle_name}")
                return

            # Ottieni/crea detector per questo veicolo
            detector = self.get_or_create_detector(vehicle_name)

            # Analizza
            result = detector.process_message(data)

            # Log periodico
            row_idx = data.get('row_index', -1)
            if row_idx % 10 == 0:
                mse = result.get('reconstruction_error')
                mse_str = f"{mse:.6f}" if mse is not None else "buffering"
                detected = result.get('anomaly_detected', False)
                print(f"🔍 [{vehicle_name}] Row {row_idx} | MSE: {mse_str} | Anomaly: {detected}")

            # Pubblica risultato su topic anomalies (solo se abbiamo un risultato valido)
            if result.get('reconstruction_error') is not None:
                anomaly_topic = f"fridge/{vehicle_name}/anomalies"

                anomaly_message = {
                    "vehicleName": vehicle_name,
                    "timestamp": data.get("timestamp", datetime.now(timezone.utc).isoformat()),
                    "rowIndex": result.get('row_index', -1),
                    "reconstructionError": result['reconstruction_error'],
                    "isAnomaly": result['is_anomaly'],
                    "anomalyCounter": result['anomaly_counter'],
                    "normalCounter": result['normal_counter'],
                    "anomalyDetected": result['anomaly_detected']
                }

                if result.get('message'):
                    anomaly_message['alertMessage'] = result['message']

                client.publish(anomaly_topic, json.dumps(anomaly_message))

        except json.JSONDecodeError as e:
            print(f"❌ JSON non valido: {e}")
        except Exception as e:
            print(f"❌ Errore processing messaggio: {e}")
            import traceback
            traceback.print_exc()

    def get_status(self) -> dict:
        """Restituisce lo stato del servizio."""
        detectors_status = {}
        for vehicle, detector in self.detectors.items():
            detectors_status[vehicle] = {
                "messages_processed": detector.messages_processed,
                "buffer_size": len(detector.data_buffer),
                "anomaly_detected": detector.anomaly_detected,
                "anomaly_counter": detector.anomaly_counter,
                "normal_counter": detector.normal_counter
            }

        return {
            "model_loaded": self.model is not None,
            "scaler_loaded": self.scaler is not None,
            "mqtt_connected": self.mqtt_connected,
            "total_messages_received": self.total_messages_received,
            "active_vehicles": list(self.detectors.keys()),
            "detectors": detectors_status
        }


# =============================================================================
# FASTAPI APP
# =============================================================================

service = AnomalyDetectorService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup e shutdown."""
    print("🚀 Avvio Anomaly Detector Service...")
    service.load_model()
    service.connect_mqtt()
    print("✅ Anomaly Detector Service pronto!")
    print("📡 In ascolto su fridge/+/telemetry...")
    yield
    print("🛑 Chiusura Anomaly Detector Service...")
    service.disconnect_mqtt()
    print("✅ Anomaly Detector Service chiuso!")


app = FastAPI(
    title="Anomaly Detector Service",
    description="Riceve telemetria via MQTT, rileva anomalie con LSTM Autoencoder",
    version="2.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {
        "name": "Anomaly Detector Service",
        "description": "Sottoscrive MQTT, analizza con autoencoder, pubblica anomalie",
        "subscribes_to": "fridge/+/telemetry",
        "publishes_to": "fridge/{vehicle_name}/anomalies",
        "endpoints": {
            "GET /status": "Stato del servizio e dei detector attivi",
            "GET /health": "Health check",
            "POST /reset/{vehicle_name}": "Reset detector per un veicolo",
            "POST /reset": "Reset tutti i detector"
        }
    }


@app.get("/status")
def status():
    """Stato dettagliato del servizio."""
    return service.get_status()


@app.get("/health")
def health():
    """Health check."""
    return {
        "status": "healthy",
        "model_loaded": service.model is not None,
        "mqtt_connected": service.mqtt_connected,
        "active_vehicles": len(service.detectors)
    }


@app.post("/reset/{vehicle_name}")
def reset_vehicle(vehicle_name: str):
    """Reset del detector per un veicolo specifico."""
    if vehicle_name in service.detectors:
        service.detectors[vehicle_name].reset()
        del service.detectors[vehicle_name]
        return {"success": True, "message": f"Detector resettato per {vehicle_name}"}
    return {"success": False, "message": f"Nessun detector attivo per {vehicle_name}"}


@app.post("/reset")
def reset_all():
    """Reset di tutti i detector."""
    count = len(service.detectors)
    for detector in service.detectors.values():
        detector.reset()
    service.detectors.clear()
    return {"success": True, "message": f"Resettati {count} detector"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)