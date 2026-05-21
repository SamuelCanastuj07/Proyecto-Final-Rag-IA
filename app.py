import os
import ollama
import streamlit as st
import shutil
from dotenv import load_dotenv
from git import Repo
from pypdf import PdfReader
from openpyxl import load_workbook
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from openai import OpenAI

def leer_archivo(archivo):
    nombre = archivo.name.lower()
    texto = ""

    if nombre.endswith(".pdf"):
        pdf = PdfReader(archivo)
        for i, pagina in enumerate(pdf.pages):
            contenido = pagina.extract_text()
            if contenido:
                texto += f"\n[FUENTE: {archivo.name} | PÁGINA: {i + 1}]\n{contenido}"

    elif nombre.endswith(".xlsx"):
        wb = load_workbook(archivo, data_only=True)
        for hoja in wb.sheetnames:
            ws = wb[hoja]
            texto += f"\n[FUENTE: {archivo.name} | HOJA: {hoja}]\n"
            for fila in ws.iter_rows(values_only=True):
                texto += " | ".join([str(celda) if celda is not None else "" for celda in fila]) + "\n"

    elif nombre.endswith(".drawio") or nombre.endswith(".xml"):
        contenido = archivo.read().decode("utf-8", errors="ignore")
        texto += f"\n[FUENTE: {archivo.name} | DRAWIO/XML]\n"
        texto += contenido

    else:
        contenido = archivo.read().decode("utf-8", errors="ignore")
        extensiones_codigo = [".py", ".js", ".ts", ".html", ".css", ".sql", ".json"]

        if any(nombre.endswith(ext) for ext in extensiones_codigo):
            texto = f"\n[FUENTE: {archivo.name} | CÓDIGO FUENTE]\n"
        else:
            texto = f"\n[FUENTE: {archivo.name} | DOCUMENTO TEXTO]\n"

        texto += contenido

    return texto


def leer_repositorio_git(url_repo):
    carpeta_repo = "repo_clonado"

    if os.path.exists(carpeta_repo):
        shutil.rmtree(carpeta_repo)

    Repo.clone_from(url_repo, carpeta_repo)

    texto = ""
    extensiones_permitidas = [".py", ".js", ".ts", ".html", ".css", ".sql", ".json", ".md"]

    for raiz, carpetas, archivos in os.walk(carpeta_repo):
        carpetas[:] = [c for c in carpetas if c not in ["node_modules", ".git", "venv", "__pycache__"]]

        for archivo in archivos:
            ruta = os.path.join(raiz, archivo)

            if any(archivo.endswith(ext) for ext in extensiones_permitidas):
                try:
                    with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
                        contenido = f.read()

                    texto += f"\n[FUENTE: {ruta} | REPOSITORIO GIT]\n"
                    texto += contenido + "\n"

                except:
                    pass

    return texto

st.set_page_config(
    page_title="Arquitecto de Software IA",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Sistema RAG - Arquitecto de Software Senior")
st.write("Sistema inteligente de trazabilidad y análisis de software.")

if "historial" not in st.session_state:
    st.session_state.historial = []

api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    st.success("API Key cargada correctamente.")
else:
    st.info("Modo local activo con Ollama. No se requiere API Key de OpenAI.")

st.sidebar.title("📂 Carga de documentos")

archivos = st.sidebar.file_uploader(
    "Sube archivos del proyecto",
    type=["pdf", "xlsx", "csv", "json", "md", "txt", "xml", "drawio", "py", "js", "ts", "html", "css", "sql"],
    accept_multiple_files=True
)

if "documentos" not in st.session_state:
    st.session_state.documentos = []

documentos = st.session_state.documentos

chunks = []
db = None

st.sidebar.subheader("🔗 Repositorio Git")

url_repo = st.sidebar.text_input("URL del repositorio GitHub/GitLab")

if st.sidebar.button("Clonar repositorio"):
    if url_repo:
        with st.spinner("Clonando y leyendo repositorio..."):
            texto_repo = leer_repositorio_git(url_repo)

            st.session_state.documentos.append({
                "nombre": url_repo,
                "contenido": texto_repo
            })

        st.sidebar.success("Repositorio clonado correctamente.")

    else:
        st.sidebar.warning("Ingresa una URL de repositorio.")


if archivos or documentos:
    st.subheader("📄 Archivos cargados")

    for archivo in archivos:
        st.write(f"✅ {archivo.name}")

        texto_extraido = leer_archivo(archivo)

        documentos.append({
            "nombre": archivo.name,
            "contenido": texto_extraido
        })

        with st.expander(f"Ver contenido extraído de {archivo.name}"):
            st.text(texto_extraido[:3000])

if documentos:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    for doc in documentos:
        partes = splitter.split_text(doc["contenido"])

        for parte in partes:
            chunks.append({
                "texto": parte,
                "fuente": doc["nombre"]
            })

    st.subheader("🧩 Fragmentos generados")
    st.write(f"Total de chunks: {len(chunks)}")

    with st.expander("Ver chunks"):
        for i, chunk in enumerate(chunks[:10]):
            st.write(f"Chunk {i + 1} - Fuente: {chunk['fuente']}")
            st.code(chunk["texto"])

    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    textos = [chunk["texto"] for chunk in chunks]

    metadatos = [
        {"fuente": chunk["fuente"]}
        for chunk in chunks
    ]

    db = Chroma.from_texts(
        textos,
        embeddings,
        metadatas=metadatos
    )

    st.success("Base vectorial creada correctamente.")

    st.subheader("💬 Chat técnico")

    if st.session_state.historial:
        with st.expander("Ver historial de conversación"):
         for item in st.session_state.historial:
            st.write(f"👤 Usuario: {item['pregunta']}")
            st.write(f"🤖 IA: {item['respuesta']}")
            st.divider()

pregunta = st.text_input("Haz una pregunta sobre el sistema:")

if st.button("Consultar"):
    if not pregunta:
        st.warning("Escribe una pregunta.")
    elif db is None:
        st.warning("Primero debes subir un documento.")
    else:
        resultados = db.similarity_search(pregunta, k=5)

        contexto = ""
        fuentes = []

        for resultado in resultados:
            contexto += resultado.page_content + "\n\n"
            fuente = resultado.metadata["fuente"]

            if fuente not in fuentes:
                fuentes.append(fuente)
        
        historial_texto = ""

        for item in st.session_state.historial[-3:]:
            historial_texto += f"Usuario: {item['pregunta']}\n"
            historial_texto += f"IA: {item['respuesta']}\n\n"


        prompt = f"""
        Eres un Arquitecto de Software Senior especializado en análisis técnico de software.

        SIEMPRE debes responder en español.

        REGLAS IMPORTANTES:
        - SOLO puedes responder usando el contexto proporcionado.
        - NO inventes tecnologías, funciones, módulos ni archivos.
        - NO asumas información que no aparece en el contexto.
        - Si algo no existe en el contexto, responde exactamente:
         "No encontré esa información en los documentos cargados."
        - Prioriza siempre los documentos cargados sobre tu conocimiento general.
        - Sé técnico, claro y profesional.

        Historial de conversación:
        {historial_texto}

        Contexto:
        {contexto}

        Pregunta del usuario:
        {pregunta}

        Respuesta:
        """

        respuesta_ollama = ollama.chat(
                model="llama3",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

        respuesta_final = respuesta_ollama["message"]["content"]

        st.session_state.historial.append({
        "pregunta": pregunta,
         "respuesta": respuesta_final
        })

        st.subheader("🤖 Respuesta IA")
        st.write(respuesta_final)

        st.subheader("📚 Fuentes utilizadas")
        for fuente in fuentes:
            st.write(f"✅ Fuente utilizada: {fuente}")
            st.write("📌 Revisa el bloque de contexto para ver página u hoja detectada.")