import requests
from bs4 import BeautifulSoup
import os
import time
from urllib.parse import urljoin, urlparse
import re

def create_dirs():
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(TXT_DIR, exist_ok=True)

def normalize_url(url):
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

def get_links(url, content=None):
    if content is None:
        response = requests.get(url)
        content = response.content
    
    soup = BeautifulSoup(content, 'html.parser')
    links = []
    
    for a_tag in soup.find_all('a', href=True):
        href = a_tag['href']
        if href and not href.startswith(('#', 'javascript:', 'mailto:', 'tel:')):
            full_url = urljoin(url, href)
            if BASE_DOMAIN in urlparse(full_url).netloc:
                links.append(full_url)
    
    return links

def download_pdf(url):
    path_parts = urlparse(url).path.strip('/').split('/')
    filename = '_'.join(path_parts)
    if not filename:
        filename = 'index'
    
    if not filename.lower().endswith('.pdf'):
        filename += '.pdf'
    
    filename = re.sub(r'[\\/*?:"<>|]', '_', filename)
    local_filename = os.path.join(PDF_DIR, filename)
    if not os.path.exists(local_filename):
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(local_filename, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"Загружен PDF: {local_filename}")
    else:
        print(f"Файл уже существует: {local_filename}")
    
    return local_filename

def save_body_text(url, content=None):
    if content is None:
        response = requests.get(url)
        response.raise_for_status()
        content = response.content
    
    soup = BeautifulSoup(content, 'html.parser')
    
    title = soup.title.string if soup.title else ""
    if title:
        title = re.sub(r'[^\w\s-]', '_', title)
        title = re.sub(r'\s+', '_', title).strip('_')
        title = title[:50]
    
    body = soup.find('body')
    if body:
        for script in body(["script", "style"]):
            script.decompose()
        
        text = body.get_text(separator='\n', strip=True)
        text = re.sub(r'\n\s*\n', '\n\n', text)
    else:
        text = ''
        print(f"Не найден тег body в {url}")
    
    path_parts = urlparse(url).path.strip('/').split('/')
    path_identifier = '_'.join(path_parts)
    if not path_identifier:
        path_identifier = "index"
    
    if title:
        filename = f"{path_identifier}_{title}.txt"
    else:
        filename = f"{path_identifier}.txt"
    
    filename = re.sub(r'[\\/*?:"<>|]', '_', filename)
    if len(filename) > 100:
        filename = filename[:100]
    
    full_path = os.path.join(TXT_DIR, filename)
    
    with open(full_path, 'w', encoding='utf-8') as f:
        f.write(f"URL: {url}\n\n")
        f.write(text)
    
    print(f"Сохранен текст: {full_path}")
    return full_path

def parse_site(base_url):
    create_dirs()
    visited = set()
    to_visit = [base_url]
    last_request_time = 0
    processed_count = 0
    pdf_count = 0
    text_count = 0
    
    print(f"Начинаем парсинг: {base_url}")
    
    while to_visit:
        url = to_visit.pop(0)
        normalized_url = normalize_url(url)
        
        if normalized_url in visited:
            continue
        
        if BASE_DOMAIN not in urlparse(url).netloc:
            continue
        
        visited.add(normalized_url)
        processed_count += 1
        
        current_time = time.time()
        elapsed = current_time - last_request_time
        if elapsed < 1.0 / RATE_LIMIT:
            time.sleep((1.0 / RATE_LIMIT) - elapsed)
        
        try:
            print(f"[{processed_count}] Обработка: {url}")
            
            if url.lower().endswith('.pdf'):
                download_pdf(url)
                pdf_count += 1
            else:
                response = requests.get(url)
                response.raise_for_status()
                content = response.content
                
                save_body_text(url, content)
                text_count += 1
                
                links = get_links(url, content)
                new_links = 0
                for link in links:
                    normalized_link = normalize_url(link)
                    if normalized_link not in visited and link not in to_visit:
                        to_visit.append(link)
                        new_links += 1
                
                print(f"  Найдено {new_links} новых ссылок")
        
        except requests.exceptions.RequestException as e:
            print(f"  Ошибка запроса {url}: {e}")
        except Exception as e:
            print(f"  Ошибка обработки {url}: {e}")
        
        last_request_time = time.time()
    
    print(f"Парсинг завершен. Обработано {processed_count} URL.")
    print(f"Загружено {pdf_count} PDF файлов в {PDF_DIR}")
    print(f"Сохранено {text_count} текстовых файлов в {TXT_DIR}")

if __name__ == '__main__':
    BASE_URL = 'https://www.skala-r.ru/products/'
    BASE_DOMAIN = 'skala-r.ru'
    PDF_DIR = 'pdf_files'
    TXT_DIR = 'txt_files'
    RATE_LIMIT = 10 # <-- не трогаем. У сайта нет защиты от DDOS

    parse_site(BASE_URL)
