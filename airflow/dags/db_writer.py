"""
db_writer.py — SQLAlchemy helper to write AQI data into MariaDB star schema
CMP6230 | Bidhan K.C
"""
import os
import logging
from sqlalchemy import create_engine, text

log = logging.getLogger(__name__)

DB_URL = os.environ.get(
    "MARIADB_URL",
    "mysql+pymysql://admin:C0lumnStore!@columnstore:3306/aqi_datawarehouse"
)

def get_engine():
    return create_engine(DB_URL, pool_pre_ping=True)

def get_or_create_country(conn, country_name):
    if not country_name or str(country_name).strip() == "":
        country_name = "Unknown"
    row = conn.execute(
        text("SELECT country_id FROM dim_country WHERE country_name = :c"),
        {"c": country_name}
    ).fetchone()
    if row:
        return row[0]
    result = conn.execute(
        text("INSERT INTO dim_country (country_name) VALUES (:c)"),
        {"c": country_name}
    )
    return result.lastrowid

def get_or_create_city(conn, city_name, country_id):
    if not city_name or str(city_name).strip() == "":
        city_name = "Unknown"
    row = conn.execute(
        text("SELECT city_id FROM dim_location WHERE city_name = :ci AND country_id = :co"),
        {"ci": city_name, "co": country_id}
    ).fetchone()
    if row:
        return row[0]
    result = conn.execute(
        text("INSERT INTO dim_location (city_name, country_id) VALUES (:ci, :co)"),
        {"ci": city_name, "co": country_id}
    )
    return result.lastrowid

def get_category_id(conn, category_name):
    row = conn.execute(
        text("SELECT category_id FROM dim_aqi_category WHERE category_name = :n"),
        {"n": category_name}
    ).fetchone()
    return row[0] if row else None

def write_aqi_records(df):
    """
    df must have columns:
    Country, City, AQI Value, CO AQI Value, Ozone AQI Value,
    NO2 AQI Value, PM2.5 AQI Value, AQI Class
    """
    engine = get_engine()
    inserted = 0
    with engine.begin() as conn:
        for _, row in df.iterrows():
            country_id = get_or_create_country(conn, row.get("Country"))
            city_id    = get_or_create_city(conn, row.get("City"), country_id)
            category_id = get_category_id(conn, row.get("AQI Class"))

            conn.execute(text("""
                INSERT INTO fact_air_quality
                (city_id, category_id, aqi_value, co_aqi_value,
                 ozone_aqi_value, no2_aqi_value, pm25_aqi_value)
                VALUES (:city_id, :category_id, :aqi, :co, :ozone, :no2, :pm25)
            """), {
                "city_id": city_id,
                "category_id": category_id,
                "aqi": int(row.get("AQI Value", 0)),
                "co": int(row.get("CO AQI Value", 0)),
                "ozone": int(row.get("Ozone AQI Value", 0)),
                "no2": int(row.get("NO2 AQI Value", 0)),
                "pm25": int(row.get("PM2.5 AQI Value", 0)),
            })
            inserted += 1
    log.info("Inserted %d rows into fact_air_quality", inserted)
    return inserted
