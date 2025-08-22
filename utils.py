import os

import uuid

from bs4 import BeautifulSoup

from nltk.stem.snowball import SnowballStemmer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize 



from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, BitsAndBytesConfig


def create_document_item(entry_name, directory_path, documents_data):
    words = ""
    full_path = os.path.join(directory_path, entry_name)
    if os.path.isfile(full_path):
        with open(full_path, 'r') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
            
            h1 = soup.find('title').get_text(separator="\n")

            h2 = soup.find('h1').get_text(separator="\n")

            
            try:
                prise = soup.find("div", {"class": "CardHead__topRow"}).get_text(separator="\n")
            except AttributeError:
                prise = None
            
            card_description = soup.find("div", {"class": "CardDescription__textInner"})
            if card_description:
                words += card_description.get_text(separator="\n")
            
            curtain_containers = soup.find_all("div", {"class": "Curtain__container"})
            for curtain_container in curtain_containers:
                words += curtain_container.get_text(separator="\n")
    if words: 
        #words = " ".join(remove_russia_stop_words(words))
        title = f"{h1} > {h2}" if h2 else current_h1
        item = {
            "text": words,
            "metadata": {
                #"title": title,
                "section_h1": h1,
                "section_h2": h2 or None,
                #"section_prise": prise,
                "id": str(uuid.uuid4()),
            }
        }
        documents_data.append(item)
    return documents_data
        
def guard_message(message: list, forbidden_words: list):
    if set(message).intersection(forbidden_words): return
    return True

def stem_words(words: list):
    stemmer = SnowballStemmer("russian")
    return [stemmer.stem(word) for word in words]

def messages_to_prompt(messages):
    prompt = ""
    for message in messages:
        if message.role == 'system':
            prompt += f"<s>{message.role}\n{message.content}</s>\n"
        elif message.role == 'user':
            prompt += f"<s>{message.role}\n{message.content}</s>\n"
        elif message.role == 'bot':
            prompt += f"<s>bot\n"

    # ensure we start with a system prompt, insert blank if needed
    if not prompt.startswith("<s>system\n"):
        prompt = "<s>system\n</s>\n" + prompt

    # add final assistant prompt
    prompt = prompt + "<s>bot\n"
    return prompt

def completion_to_prompt(completion):
    return f"<s>system\n</s>\n<s>user\n{completion}</s>\n<s>bot\n"

def remove_russia_stop_words(text):
    # Токенизация и приведение к нижнему регистру
    tokens = word_tokenize(text.lower())
    
    # Получение списка стоп-слов для русского языка
    stop_words = set(stopwords.words('russian'))
    
    # Фильтрация стоп-слов
    return [word for word in tokens if word not in stop_words and word.isalpha()]


