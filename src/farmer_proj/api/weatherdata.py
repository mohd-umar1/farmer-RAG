
import requests

class WeatherDataService:

    def __init__(self):
        self.geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
        self.weather_url = "https://api.open-meteo.com/v1/forecast"

    def get_coordinates(self, city):

        params = {
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        }

        response = requests.get(self.geocoding_url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()

        if not data.get("results"):
            return None

        location = data["results"][0]

        return {
            "city": location["name"],
            "latitude": location["latitude"],
            "longitude": location["longitude"]
        }

    def get_weather(self, city):

        location = self.get_coordinates(city)

        if not location:
            return {"error": "City not found"}

        params = {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "precipitation",
                "rain",
                "wind_speed_10m"
            ],
            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "precipitation_probability_max"
            ],
            "timezone": "auto",
            "forecast_days": 3
        }

        response = requests.get(self.weather_url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()

        current = data["current"]
        daily = data["daily"]

        return {
            "city": location["city"],
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "feels_like": current["apparent_temperature"],
            "rainfall": current["rain"],
            "precipitation": current["precipitation"],
            "wind_speed": current["wind_speed_10m"],
            "forecast": [
                {
                    "date": daily["time"][i],
                    "max_temperature": daily["temperature_2m_max"][i],
                    "min_temperature": daily["temperature_2m_min"][i],
                    "rainfall": daily["precipitation_sum"][i],
                    "rain_probability": daily["precipitation_probability_max"][i]
                }
                for i in range(len(daily["time"]))
            ]
        }

