from flask import Flask
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv
from langchain_text_splitters import CharacterTextSplitter

app = Flask(__name__)

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,  
    google_api_key=gemini_api_key 
)

@app.route('/StuffDocumentsChain', methods = ['POST'])
def  Stuff_doc():

    loader = WebBaseLoader('https://www.w3schools.com/python/python_intro.asp')
    documents = loader.load()

    prompt = PromptTemplate(
        input_variables=["context"],
        template=
        """
        Summarize the following document in simple language:
        {context}
        """
    )

    llmchain = create_stuff_documents_chain(llm, prompt)
    result = llmchain.invoke({"context": documents})

    return result

@app.route('/map_reduce', methods=['POST'])
def map_reduce_summary():

    url = [
        "https://www.w3schools.com/python/numpy/numpy_intro.asp",
        "https://www.w3schools.com/python/numpy/numpy_creating_arrays.asp"
    ]

    loader = WebBaseLoader(url)
    docs = loader.load()

    splitter = CharacterTextSplitter.from_tiktoken_encoder(chunk_size=600)
    split_docs = splitter.split_documents(docs)

    map_prompt = PromptTemplate(
        input_variables=["context"],
        template="""
        Write a concise summary of the following content:

        {context}

        Summary:
        """
    )

    map_chain = map_prompt | llm | StrOutputParser()

    summaries = []
    for doc in split_docs:
        summaries.append(
            map_chain.invoke({"context": doc.page_content})
        )

    reduce_prompt = PromptTemplate(
        input_variables=["context"],
        template="""
        The following are summaries of multiple documents:
        {context}

        Combine them into a single detailed summary:
        """
    )

    reduce_chain = reduce_prompt | llm | StrOutputParser()

    summary = reduce_chain.invoke({"context":(summaries)})

    return summary

if __name__ == "__main__":
    app.run(debug=True)