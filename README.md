# Fridge API - Versione Semplificata

Legge dati da CSV e li pubblica su MQTT simulando uno stream real-time.

## Struttura

```
fridge-api-simple/
├── main.py              # Tutto il codice
├── requirements.txt
├── datasets/
│   ├── camion1.csv      # Dataset di esempio
│   ├── camion2.csv      # (da creare)
│   ├── camion3.csv      # (da creare)
│   └── camion4.csv      # (da creare)
└── README.md
```

## Installazione

```bash
pip install -r requirements.txt
```

## Avvio

```bash
# 1. Avvia broker MQTT (es. Mosquitto)
mosquitto -v

# 2. Avvia l'API
uvicorn main:app --reload --port 8000

# Oppure
python main.py
```

## Endpoints

| Metodo | Endpoint | Descrizione |
|--------|----------|-------------|
| GET | `/` | Info API |
| POST | `/stream/start/{vehicle_name}` | Avvia stream per un veicolo |
| POST | `/stream/stop` | Ferma lo stream |
| GET | `/stream/status` | Stato corrente |
| GET | `/datasets` | Lista dataset disponibili |
| GET | `/health` | Health check |

## Uso

```bash
# 1. Verifica dataset disponibili
curl http://localhost:8000/datasets

# 2. Avvia stream per camion1
curl -X POST http://localhost:8000/stream/start/camion1

# 3. Controlla stato
curl http://localhost:8000/stream/status

# 4. Ferma stream
curl -X POST http://localhost:8000/stream/stop
```

## Da Spring

```java
// Avvia
restTemplate.postForEntity("http://localhost:8000/stream/start/" + vehicleName, null, Map.class);

// Ferma
restTemplate.postForEntity("http://localhost:8000/stream/stop", null, Map.class);
```

## Topic MQTT

I dati vengono pubblicati su:
```
fridge/{vehicle_name}/telemetry
```

Esempio: `fridge/camion1/telemetry`

## Formato messaggio MQTT

```json
{
    "time_min": 5,
    "T_amb": 25.6,
    "T_set": 4.0,
    "T_cab": 12.5,
    "T_evap_sat": -9.5,
    "T_cond_sat": 39.1,
    "P_suc_bar": 2.28,
    "P_dis_bar": 10.02,
    "N_comp_Hz": 59.2,
    "SH_K": 6.3,
    "P_comp_W": 1078.3,
    "Q_evap_W": 1842.1,
    "COP": 1.7,
    "frost_level": 0.045,
    "door_open": 0,
    "defrost_on": 0,
    "fault": "NORMAL",
    "fault_id": 0,
    "vehicle_name": "camion1",
    "timestamp": "2024-01-15T10:30:45.123456",
    "row_index": 5
}
```

## Creare dataset

Usa lo script `fridge_dataset_generator.py` per generare i CSV, poi rinominali:
- `fridge_fault_timeseries_dataset_truck1.csv` → `datasets/camion1.csv`
- ecc.

Oppure crea CSV manualmente con le colonne richieste.
