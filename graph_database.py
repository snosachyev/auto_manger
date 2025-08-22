from llama_index.core import StorageContext
from llama_index.core.graph_stores import SimpleGraphStore


class graphKnowledge():
    def __init__(self, persist_dir):
        self.persist_dir = persist_dir

        # Создаем простое графовое хранилище
        self.graph_store=SimpleGraphStore.from_persist_dir(
            persist_dir=persist_dir
        )

        # Устанавливаем информацию о хранилище в StorageContext
        self.storage_context  = StorageContext.from_defaults(
            graph_store=self.graph_store
        )

    def save_storage(self):
        # Сохраняем данные базы
        self.storage_context.persist(persist_dir=self.persist_dir)
    