import requests
import os

url = "https://raw.githubusercontent.com/karpathy/char-rnn/refs/heads/master/data/tinyshakespeare/input.txt"
file_path = "shakespeare.txt"

if not os.path.exists(file_path):
    response = requests.get(url)
    response.raise_for_status()
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(response.text)
        
    print(f"dataset downloaded successfully to {file_path}")
else:
    print(f"dataset already exists at {file_path}")