https://www.cloudskillsboost.google/course_templates/984/labs/463332


LangChain provides classes to load data from different sources.
Some useful data loaders
- https://python.langchain.com/docs/integrations/document_loaders/google_cloud_storage_directory
- https://python.langchain.com/docs/integrations/document_loaders
- https://python.langchain.com/docs/integrations/document_loaders/recursive_url
- https://python.langchain.com/docs/modules/data_connection/document_loaders/pdf
- https://python.langchain.com/docs/integrations/document_loaders/wikipedia
- https://python.langchain.com/docs/modules/data_connection/document_loaders/json
- https://python.langchain.com/docs/modules/data_connection/document_loaders/

- https://www.trychroma.com/
- https://cloud.google.com/vertex-ai/docs/vector-search/overview

VertexAI Workbench
################################################################
1. select 'User-managed-noteboos'
2. see 'generative-ai-jupyterlab' - select 'Open Jupyterlab'
-	In Jupyterlab - select 'create_text_embeddings_using_langchain.ipynb'

3. Install VertexAI SDK
- !pip3 install --user \
    langchain \
    wikipedia \
    chromadb \
    google-cloud-aiplatform \
    langchain-google-vertexai \
    langchain-community

# Restart kernel after installs so that your environment can access the new packages
import IPython
import time

app = IPython.Application.instance()
app.kernel.do_shutdown(True)

# Load libraries
from langchain.document_loaders import WikipediaLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_google_vertexai import VertexAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import RetrievalQA, ConversationalRetrievalChain

################################################################
# Define project information
import sys

PROJECT_ID = "qwiklabs-gcp-00-5a0bc8424b65"  # @param {type:"string"}
LOCATION = "us-central1"  # @param {type:"string"}

# if not running on colab, try to get the PROJECT_ID automatically
if "google.colab" not in sys.modules:
    import subprocess

    PROJECT_ID = subprocess.check_output(
        ["gcloud", "config", "get-value", "project"], text=True
    ).strip()

print(f"Your project ID is: {PROJECT_ID}")

4. Load Documents
# Task 1. Use the WikipediaLoader to load documents related to queries
docs = WikipediaLoader(query="Machine Learning", load_max_docs=10).load()
docs += WikipediaLoader(query="Deep Learning", load_max_docs=10).load()
docs += WikipediaLoader(query="Neural Networks", load_max_docs=10).load()

# Take a look at a single document
docs[0]

################################################################
# Task 2. Use the RecursiveCharacterTextSplitter class to split the documents into chunks for embedding
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 2000,
    chunk_overlap  = 100,
    # length_function = len,
)

chunks = text_splitter.split_documents(docs)
# print chunks and check

# Look at the first two chunks
chunks[0:2]

print(f'Number of documents: {len(docs)}')
print(f'Number of chunks: {len(chunks)}')

################################################################
5. Vectorize/Embed Document Chunks
# Task 3. Create vector store using embeddings
embeddings = VertexAIEmbeddings(model_name="textembedding-gecko@latest", project=PROJECT_ID)

# set persist directory so the vector store is saved to disk
db = Chroma.from_documents(chunks, embedding, persist_directory="./vectorstore")

# vector store
retriever = db.as_retriever(
    search_type="similarity",
    search_kwargs={"k":5} # number of nearest neighbors to retrieve
)

# PaLM API
# You can also set temperature, top_p, top_k
llm = VertexAI(
    model_name="text-bison",
    max_output_tokens=1024
)

# q/a chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

################################################################
# QUERY
def ask_question(question: str):
    response = qa({"query": question})
    print(f"Response: {response['result']}\n")

    citations = {doc.metadata['source'] for doc in response['source_documents']}
    print(f"Citations: {citations}\n")

    # uncomment below to print source chunks used
    # print(f"Source Chunks Used: {response['source_documents']}")

6. Print Response
- ask_question("What technology underpins large language models?")
- ask_question("When was the transformer invented?")

################################################################
















