import requests

data = {
    "features": {
        "Age": 30,
        "Sex": "M",
        "BP": "HIGH",
        "Cholesterol": "NORMAL",
        "Na_to_K": 15.5
    }
}

response = requests.post("http://localhost:3000/predict", json=data)
print(response.json())
