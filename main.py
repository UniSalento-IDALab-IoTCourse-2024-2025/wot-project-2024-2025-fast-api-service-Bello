"""
Fridge API - Versione Semplificata
Legge dati da CSV e li pubblica su MQTT simulando uno stream real-time.
"""

import json
import time
import threading
import pandas as pd
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import paho.mqtt.client as mqtt


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

import os

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
DATASETS_DIR = Path("datasets")
STREAM_INTERVAL = 1.0  # secondi tra un messaggio e l'altro


# =============================================================================
# APP FASTAPI
# =============================================================================

app = FastAPI(
    title="Fridge API (Semplificata)",
    description="Legge CSV e pubblica su MQTT",
    version="1.0.0"
)


# =============================================================================
# MQTT CLIENT (globale)
# =============================================================================

mqtt_client: Optional[mqtt.Client] = None
mqtt_connected = False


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
    """Pubblica un messaggio su MQTT."""
    if mqtt_client and mqtt_connected:
        payload = json.dumps(data)
        mqtt_client.publish(topic, payload)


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
            "total_rows": self.total_rows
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
        """Loop principale che legge e pubblica."""
        
        topic = f"fridge/{self.vehicle_name}/telemetry"
        
        while not self.stop_event.is_set() and self.current_row < self.total_rows:
            # Leggi riga corrente
            row = self.df.iloc[self.current_row].to_dict()
            
            # Aggiungi metadata
            row["vehicle_name"] = self.vehicle_name
            row["timestamp"] = datetime.now().isoformat()
            row["row_index"] = self.current_row
            row["stream_status"] = "running"
            
            # Pubblica su MQTT
            publish_message(topic, row)
            
            print(f"📤 [{self.vehicle_name}] Riga {self.current_row + 1}/{self.total_rows}")
            
            self.current_row += 1
            time.sleep(STREAM_INTERVAL)

            # ✅ NUOVO: Fine dataset → Invia messaggio di completamento
        if self.current_row >= self.total_rows:
            print(f"✅ [{self.vehicle_name}] Dataset completato - invio messaggio di fine stream")

            end_message = {
                "vehicle_name": self.vehicle_name,
                "timestamp": datetime.now().isoformat(),
                "stream_status": "completed",  # 🔑 Chiave importante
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
# STARTUP / SHUTDOWN
# =============================================================================

@app.on_event("startup")
def on_startup():
    """All'avvio connetti a MQTT."""
    connect_mqtt()


@app.on_event("shutdown")
def on_shutdown():
    """Alla chiusura disconnetti."""
    streamer.stop()
    disconnect_mqtt()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
