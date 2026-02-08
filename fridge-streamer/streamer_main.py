"""
Fridge Streamer Service
=======================
Simula i sensori del frigorifero: legge dati da CSV e li pubblica su MQTT.
Questo servizio NON fa anomaly detection - è solo il "produttore" di dati.

Topic MQTT: fridge/{vehicle_name}/telemetry
"""

import json
import time
import os
import threading
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from typing import Optional
import paho.mqtt.client as mqtt


# =============================================================================
# CONFIGURAZIONE
# =============================================================================

MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
DATASETS_DIR = Path("datasets")
STREAM_INTERVAL = float(os.getenv("STREAM_INTERVAL", "1.0"))


# =============================================================================
# MQTT CLIENT
# =============================================================================

mqtt_client: Optional[mqtt.Client] = None
mqtt_connected = False


def connect_mqtt():
    """Connette al broker MQTT."""
    global mqtt_client, mqtt_connected

    if mqtt_connected:
        return True

    try:
        mqtt_client = mqtt.Client(client_id="fridge-streamer")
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
        print("🔌 MQTT disconnesso")


def publish_message(topic: str, data: dict):
    """Pubblica un messaggio su MQTT."""
    if mqtt_client and mqtt_connected:
        # Gestisce NaN da pandas
        cleaned = {
            k: (None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v)
            for k, v in data.items()
        }
        payload = json.dumps(cleaned)
        mqtt_client.publish(topic, payload)


# =============================================================================
# DATA STREAMER (solo lettura CSV e pubblicazione MQTT)
# =============================================================================

class DataStreamer:
    """Legge un CSV riga per riga e pubblica su MQTT, simulando sensori reali."""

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

        if self.running:
            return {
                "success": False,
                "message": f"Stream già attivo per {self.vehicle_name}. Fermalo prima."
            }

        if not mqtt_connected:
            if not connect_mqtt():
                return {
                    "success": False,
                    "message": "Impossibile connettersi al broker MQTT"
                }

        # Carica il dataset
        csv_path = DATASETS_DIR / "stream_fridge_fault_timeseries_dataset.csv"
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
        """Loop principale: legge CSV e pubblica su MQTT."""

        print(f"🔄 Stream PARTITO per {self.vehicle_name}")
        print(f"   Total rows: {self.total_rows}")
        print(f"   Intervallo: {STREAM_INTERVAL}s")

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

        # Fine dataset → Invia messaggio di completamento
        if self.current_row >= self.total_rows:
            print(f"✅ [{self.vehicle_name}] Dataset completato!")

            end_message = {
                "vehicle_name": self.vehicle_name,
                "timestamp": datetime.now().isoformat(),
                "stream_status": "completed",
                "total_rows": self.total_rows,
                "message": "Stream completed - all data sent"
            }

            publish_message(topic, end_message)
            self.running = False


# =============================================================================
# FASTAPI APP
# =============================================================================

streamer = DataStreamer()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup e shutdown."""
    print("🚀 Avvio Fridge Streamer...")
    connect_mqtt()
    print("✅ Fridge Streamer pronto!")
    yield
    print("🛑 Chiusura Fridge Streamer...")
    streamer.stop()
    disconnect_mqtt()
    print("✅ Fridge Streamer chiuso!")


app = FastAPI(
    title="Fridge Streamer Service",
    description="Simula sensori frigorifero: legge CSV e pubblica su MQTT",
    version="2.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {
        "name": "Fridge Streamer Service",
        "description": "Simula i sensori, pubblica su MQTT",
        "mqtt_topic": "fridge/{vehicle_name}/telemetry",
        "endpoints": {
            "POST /stream/start/{vehicle_name}": "Avvia stream",
            "POST /stream/stop": "Ferma stream",
            "GET /stream/status": "Stato stream",
            "GET /datasets": "Lista dataset disponibili"
        }
    }


@app.post("/stream/start/{vehicle_name}")
def start_stream(vehicle_name: str):
    result = streamer.start(vehicle_name)
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.post("/stream/stop")
def stop_stream():
    result = streamer.stop()
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.get("/stream/status")
def stream_status():
    return streamer.status()


@app.get("/datasets")
def list_datasets():
    if not DATASETS_DIR.exists():
        return {"datasets": [], "message": "Cartella datasets/ non trovata"}
    csvs = list(DATASETS_DIR.glob("*.csv"))
    return {
        "datasets": [f.stem for f in csvs],
        "count": len(csvs)
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "mqtt_connected": mqtt_connected
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)