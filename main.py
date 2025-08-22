import sys

import graph_database
import neuro_manager as nm
from guard import message_template

persist_dir = "autos_index"
gk = graph_database.graphKnowledge(persist_dir)
neuro_manager = nm.NeuroManager(gk)

query_engine = search_index.as_query_engine(similarity_top_k=10, include_text=True, verbose=True)


def get_message_template(query: str, prompt: str) -> str:
    return f"""<s>system
        {prompt}
        </s>
        <s>user
        Вопрос: {query}
        Источник:
        </s>
        """

def search(query: str, prompt: str) -> str:
    message_template = get_message_template(query, prompt)
    response = query_engine.query(message_template)
    return response.response

if __name__ == "__main__":
    prompt = """Отвечай в соответствии с Источником. Проверь, есть ли в Источнике упоминания о ключевых словах Вопроса.
    Если нет, то просто скажи: 'я не знаю'. Не придумывай!"""

    query = sys.argv[1:]
    search(query, prompt)
