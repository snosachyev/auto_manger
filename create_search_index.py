import os

import graph
import utils

from pathlib import Path

from neuro_manager import NeuroManager


# Подготавливаем данные
def create_documents(documents_data, directory_path):
    for index, entry_name in enumerate(os.listdir(directory_path)):
        print(index)
        if index not in documents_index: continue
        utils.create_document_item(entry_name, directory_path, documents_data)


def create_index(documents_data, persist_dir):
    gk = graph.graphKnowledge(persist_dir)
    neuro_manager = NeuroManager(gk)
    neuro_manager.create_embedding_from_documents_data(documents_data)
    print(neuro_manager.source_chunks)
    ### Сохранение данных
    gk.save_storage()

    neuro_manager.get_search_index()


if __name__ == "__main__":
    directory_path = Path("parsers/auto_htmls")

    # Готовим document llama_index
    # Возьмём два документа
    persist_dir = "autos_index"
    documents_index = [0, 1]
    documents_data = []

    create_documents(documents_data, directory_path)

    create_index(documents_data, persist_dir)
