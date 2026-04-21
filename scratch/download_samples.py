import urllib.request
import os

def download_image(name, url):
    print(f"Downloading {name}...")
    try:
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        )
        with urllib.request.urlopen(req) as response:
            with open(f"samples/test_{name}.jpg", 'wb') as f:
                f.write(response.read())
        print(f"✅ Success: test_{name}.jpg")
    except Exception as e:
        print(f"❌ Failed to download {name}: {e}")

classes = {
    "airplane": "https://images.unsplash.com/photo-1559103432-8412674e2098?w=200&q=80",
    "automobile": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=200&q=80",
    "bird": "https://images.unsplash.com/photo-1522926127621-f240d03eb823?w=200&q=80",
    "cat": "https://images.unsplash.com/photo-1514888286872-01d67277ad3e?w=200&q=80",
    "deer": "https://images.unsplash.com/photo-1484406566174-9da000fda645?w=200&q=80",
    "dog": "https://images.unsplash.com/photo-1517849845537-4d257902454a?w=200&q=80",
    "frog": "https://images.unsplash.com/photo-1507920700171-87289ee2bcc4?w=200&q=80",
    "horse": "https://images.unsplash.com/photo-1553284965-83fd3e82fa5a?w=200&q=80",
    "ship": "https://images.unsplash.com/photo-1544945582-3b466d874eac?w=200&q=80",
    "truck": "https://images.unsplash.com/photo-1586191582056-9443347f0e22?w=200&q=80"
}

os.makedirs("samples", exist_ok=True)
for name, url in classes.items():
    download_image(name, url)
