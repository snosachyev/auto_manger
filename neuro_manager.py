from settings import HF_TOKEN

from huggingface_hub import login

from langchain.text_splitter import CharacterTextSplitter
from llama_index.core import Document, KnowledgeGraphIndex, StorageContext, load_indices_from_storage

from llm_settings import set_llm_settings


login(HF_TOKEN, add_to_git_credential=True)

set_llm_settings()

# Объявляем класс нейро-сотрудника
class NeuroManager():
    search_index = None
    source_chunks = []
    def __init__(self, gk):
        self.search_index = None    # атрибут для хранения ссылки на базу знаний (если None, то модель не обучена)
        # Список документов, полученных из фрагментов текста
        self.gk = gk # указатель на класс графов знаний, используем композицию


    def create_embedding_from_documents_data(self, data):
        
        # Разделяем текст на строки по \n (перенос на новую строку) или длине фрагмента (chunk_size=1024) с помощью сплитера
        # chunk_overlap=0 - означает, что фрагменты не перекрываются друг с другом.
        # Если больше нуля, то захватываем дополнительное число символов от соседних чанков.
        splitter = CharacterTextSplitter(separator="\n", chunk_size=1024, chunk_overlap=0)

        for item in data:
            # Применяем splitter (функцию расщепления) к данным и перебираем все получившиеся чанки (фрагменты)
            for chunk in splitter.split_text(item['text']):
                # LangChain работает с документами, поэтому из текстовых чанков мы создаем фрагменты документов
                
                self.source_chunks.append(Document(text=chunk, metadata=item['metadata']))

    def get_exists_search_index(self, index=0):

        self.search_index = load_indices_from_storage(
            StorageContext.from_defaults(persist_dir=self.gk.persist_dir)
        )
        print(self.search_index)
        return self.search_index[index]

    
    def add_document_to_index(self):
        self.search_index.from_documents( documents=self.source_chunks,  # данные для построения графов
                                           max_triplets_per_chunk=3,        # сколько обработывать триплетов связей для каждого блока данных
                                           show_progress=True,              # показывать процесс выполнениget_search_indexя
                                           include_embeddings=True,         # включение векторных вложений в индекс для расширенной аналитики
                                           storage_context=self.gk.storage_context) # куда сохранять результаты
        
    def get_search_index(self):
        # Запускаем генерацию индексов из документа с помощью KnowlegeGraphIndex
        self.search_index =  KnowledgeGraphIndex.from_documents( documents=self.source_chunks,  # данные для построения графов
                                           max_triplets_per_chunk=3,        # сколько обработывать триплетов связей для каждого блока данных
                                           show_progress=True,              # показывать процесс выполнения
                                           include_embeddings=True,         # включение векторных вложений в индекс для расширенной аналитики
                                           storage_context=self.gk.storage_context) # куда сохранять результаты
        return self.search_index
    
