import os
import re
import requests
from bs4 import BeautifulSoup
from time import sleep

BASE_URL = "https://ukiyo-e.org/artist/shotei-takahashi"
IMG_DIR = "downloaded_images"

os.makedirs(IMG_DIR, exist_ok=True)


# There are 600+ images, 100 per page (adjust as needed)
IMAGES_PER_PAGE = 100
TOTAL_IMAGES = 482  # Adjust if you know the exact number
STARTS = list(range(0, TOTAL_IMAGES, IMAGES_PER_PAGE))

img_url_pattern = re.compile(r'https://ukiyo-e.org/image/[^\)\s]+')

def get_image_urls_from_page(page_num):
    if page_num == 0:
        url = BASE_URL
    else:
        url = f"{BASE_URL}?start={page_num}"
    print(f"Fetching {url}")
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, 'html.parser')
    urls = set()
    # Only collect image links that are in the main results section (not nav, not repeated)
    main_container = soup.find('div', id='main-container')
    if main_container:
        results = main_container.find('div', id='results')
        if results:
            for a in results.find_all('a', href=True):
                href = a['href']
                if href.startswith('/image/'):
                    urls.add('https://ukiyo-e.org' + href)
                elif href.startswith('https://ukiyo-e.org/image/'):
                    urls.add(href)
    # Fallback: if structure changes, use old method but warn
    if not urls:
        print('Warning: Could not find results section, falling back to all links.')
        for a in soup.find_all('a', href=True):
            href = a['href']
            if href.startswith('/image/'):
                urls.add('https://ukiyo-e.org' + href)
            elif href.startswith('https://ukiyo-e.org/image/'):
                urls.add(href)
    return list(urls)

def download_image(url):
    # url is a page like https://ukiyo-e.org/image/artelino/10709g1
    page_resp = requests.get(url, timeout=20)
    if page_resp.status_code != 200:
        print(f"Failed to fetch page: {url}")
        return
    soup = BeautifulSoup(page_resp.text, 'html.parser')
    # Try to find the full image link (usually .jpg)
    img_tag = soup.find('a', href=True, text=lambda t: t and 'Download Image' in t)
    if not img_tag:
        # Fallback: look for the first .jpg in the page
        jpg_links = [a['href'] for a in soup.find_all('a', href=True) if a['href'].endswith('.jpg')]
        if jpg_links:
            img_url = jpg_links[0]
        else:
            print(f"No image found on page: {url}")
            return
    else:
        img_url = img_tag['href']
    if not img_url.startswith('http'):
        img_url = 'https://data.ukiyo-e.org' + img_url if img_url.startswith('/artelino') else img_url
    fname = img_url.split('/')[-1]
    out_path = os.path.join(IMG_DIR, fname)
    if os.path.exists(out_path):
        print(f"Already downloaded: {fname}")
        return
    try:
        r = requests.get(img_url, timeout=30)
        if r.status_code == 200:
            with open(out_path, 'wb') as f:
                f.write(r.content)
            print(f"Downloaded: {fname}")
        else:
            print(f"Failed to download image {img_url} (status {r.status_code})")
    except Exception as e:
        print(f"Error downloading image {img_url}: {e}")

def main():
    # Download images page by page using the correct ?start= param
    for start in STARTS:
        urls = get_image_urls_from_page(start)
        print(f"Found {len(urls)} images for start={start}")
        for url in sorted(urls):
            download_image(url)
            sleep(0.2)  # Be polite
        sleep(1)  # Be polite to the server

if __name__ == "__main__":
    main()
