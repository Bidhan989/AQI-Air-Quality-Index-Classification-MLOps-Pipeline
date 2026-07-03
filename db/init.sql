CREATE DATABASE IF NOT EXISTS aqi_datawarehouse;
USE aqi_datawarehouse;

CREATE TABLE IF NOT EXISTS dim_country (
    country_id   INT AUTO_INCREMENT PRIMARY KEY,
    country_name VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_location (
    city_id    INT AUTO_INCREMENT PRIMARY KEY,
    city_name  VARCHAR(100) NOT NULL,
    country_id INT NOT NULL,
    FOREIGN KEY (country_id) REFERENCES dim_country(country_id)
);

CREATE TABLE IF NOT EXISTS dim_aqi_category (
    category_id   INT AUTO_INCREMENT PRIMARY KEY,
    category_name VARCHAR(50) NOT NULL UNIQUE
);

INSERT IGNORE INTO dim_aqi_category (category_name) VALUES
    ('Good'), ('Moderate'), ('Unhealthy');

CREATE TABLE IF NOT EXISTS fact_air_quality (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    city_id         INT NOT NULL,
    category_id     INT,
    aqi_value       INT,
    co_aqi_value    INT,
    ozone_aqi_value INT,
    no2_aqi_value   INT,
    pm25_aqi_value  INT,
    recorded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (city_id)     REFERENCES dim_location(city_id),
    FOREIGN KEY (category_id) REFERENCES dim_aqi_category(category_id)
);
