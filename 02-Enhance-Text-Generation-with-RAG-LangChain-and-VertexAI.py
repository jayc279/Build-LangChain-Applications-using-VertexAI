https://www.cloudskillsboost.google/course_templates/984/labs/463333

Retrieval Augmented Generation (RAG) is a technique that allows language models to 
access and utilize external knowledge sources (commonly a vector database) when generating text, 
making their responses more accurate and informed.

The benefits of using the RAG technique are the following:
################################################################
Improved Factual Accuracy: RAG helps language models stay grounded in real-world information, 
mitigating hallucinations (incorrect/fabricated statements) and ensuring outputs align 
with external sources

Enhanced Reasoning: By accessing relevant knowledge, RAG improves the ability of language models 
to understand complex topics and generate more insightful responses.

Adaptability to Changing Information: Since knowledge is actively retrieved from external sources, 
RAG facilitates updates and helps the language model stay current.

################################################################
https://python.langchain.com/docs/integrations/retrievers/docarray_retriever
https://cloud.google.com/vertex-ai/docs/vector-search/overview

Objectives:
# USING  Gemini's embedding-001 model
- Leverage the Gemini python SDK to generate content without LangChain
- Prepare a private knowledge base using DocArray to index embeddings of documents
- Generate embeddings with Gemini. Use Gemini's embedding-001 model to create representations of text as vector data
- Create a query-based retrieval system: retrieve relevant documents from the knowledge base based on an input query
- Implement RAG with Gemini: Provide relevant context with a query submitted to a LLM, in this case, the 
	- gemini-pro model to enhance generated results

1. Select VertexAI -> Workbench -> 'User-managed-notebooks' -> Click on 'JupyterLab'

%%capture
!pip -q install langchain_experimental langchain_core
!pip -q install google-generativeai==0.3.1
!pip -q install google-ai-generativelanguage==0.4.0
!pip -q install langchain-google-genai
!pip -q install wikipedia
!pip -q install "langchain[docarray]"
!pip -q install --upgrade protobuf google.protobuf
!pip install docarray  # package missing from LAB

# RESTART KERNEL AFTER INSTALLATION
import os
import google.generativeai as genai

from IPython.display import display
from IPython.display import Markdown
from google.protobuf.empty_pb2 import Empty

key_name = !gcloud services api-keys list --filter="gemini-api-key" --format="value(name)"
key_name = key_name[0]

api_key = !gcloud services api-keys get-key-string $key_name --location="us-central1" --format="value(keyString)"
api_key = api_key[0]

os.environ["GOOGLE_API_KEY"] = api_key

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# List the genai models with their descriptions
models = [m for m in genai.list_models()]
models

# Generate Text using Gemini directly with Python SDK
# generate text
prompt = 'Who are you and what can you do?'
model = genai.GenerativeModel('gemini-pro')
response = model.generate_content(prompt)
Markdown(response.candidates[0].content.parts[0].text)

# Basic LLM Chain
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.7)
result = llm.invoke("What is a LLM?")
Markdown(result.content)

for chunk in llm.stream("Write a haiku about LLMs."):
    print(chunk.content)
    print("---")

# Basic MultiChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser


model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.7)
prompt = ChatPromptTemplate.from_template(
    "tell me a short joke about {topic}"
)

output_parser = StrOutputParser()
chain = prompt | model | output_parser
chain.invoke({"topic": "machine learning"})

# A more compilated CHAIN - RAG
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import DocArrayInMemorySearch

model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.7)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

from langchain.document_loaders import WikipediaLoader

# use Wikipedia loader to create some docs to use..
docs = WikipediaLoader(query="Machine Learning", load_max_docs=10).load()
docs += WikipediaLoader(query="Deep Learning", load_max_docs=10).load()
docs += WikipediaLoader(query="Neural Networks", load_max_docs=10).load()

# Take a look at a single document
docs[0]

vectorstore = DocArrayInMemorySearch.from_documents(
    docs,
    embedding=embeddings # passing in the model to embed documents..
)

retriever = vectorstore.as_retriever()

retriever.get_relevant_documents("what is machine learning?")
retriever.get_relevant_documents("what is gemini pro?")

template = """Answer the question a a full sentence, based only on the following context:
{context}

Return you answer in three back ticks

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

from langchain.schema.runnable import RunnableMap
retriever.get_relevant_documents("What is a graident boosted tree?")

chain = RunnableMap({
    "context": lambda x: retriever.get_relevant_documents(x["question"]),
    "question": lambda x: x["question"]
}) | prompt | model | output_parser

chain.invoke({"question": "What is machine learning?"})
chain.invoke({"question": "When was the transformer invented?"})





















