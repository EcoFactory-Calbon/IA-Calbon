import os
import pymongo
from dotenv import load_dotenv
from langchain.tools import tool
from collections import Counter

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL")

def get_db_connection():
    client = pymongo.MongoClient(MONGO_URL)
    db = client["dbInterEco"]
    return db

@tool("query_resumo_geral_formularios")
def query_resumo_geral_formularios() -> dict:
    """
    Busca e resume as respostas de TODOS os formulários enviados,
    agregando a contagem de cada resposta por pergunta.
    Esta ferramenta NÃO retorna informações de um usuário específico,
    apenas dados agregados e anônimos do coletivo.
    """
    db = get_db_connection()
    try:
        todos_formularios = list(db.formulario.find({}))
        if not todos_formularios:
            return {"status": "ok", "message": "Nenhum formulário encontrado para resumir."}

        perguntas_dict = {p["_id"]: p for p in db.perguntas.find({})}
        
        resumo_respostas = {}

        for form in todos_formularios:
            for resposta_usuario in form.get("respostas", []):
                id_pergunta = resposta_usuario["id_pergunta"]
                resposta_dada = resposta_usuario["resposta"]

                if id_pergunta not in resumo_respostas:
                    pergunta_info = perguntas_dict.get(id_pergunta)
                    if pergunta_info:
                        resumo_respostas[id_pergunta] = {
                            "pergunta": pergunta_info["pergunta"],
                            "categoria": pergunta_info["categoria"],
                            "respostas": Counter()
                        }
                
                if id_pergunta in resumo_respostas:
                    resumo_respostas[id_pergunta]["respostas"][resposta_dada] += 1
        
        lista_resumo = list(resumo_respostas.values())

        return {
            "status": "ok",
            "total_formularios_analisados": len(todos_formularios),
            "resumo_por_pergunta": lista_resumo
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

TOOLS = [
    query_resumo_geral_formularios
]