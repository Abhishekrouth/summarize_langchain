# Summarization with LangChain

This is a flask based app where documents/URL are summarized using two langchain methods:

1. Stuff Documents Chain
2. Map Reduce Chain

## Features:

* ChatGoogleGenerativeAI: To initailise LLM (Gemini)
* StuffDocumentsChain: To apply stuff document method and summarize a give url
* WebBaseLoader: To load a URL using Beautiful Soup (bs4)
* create_stuff_documents_chain: To perform Stuff Document Chain method
* CharacterTextSplitter.from_tiktoken_encoder: To split a large documents/URL into 
  chunks sizes of 600 
* StrOutputParser: To return the response in text format

## Endpoints:

1. '/StuffDocumentsChain' POST: To take one url and summarize it using stuff document
2. '/map_reduce' POST: To take multiple urls and summarize it in map reduce chain method of Langchain

## Technologies used:

1. Flask
2. Langchain
3. google-genai
4. Beautiful Soup


### Sample Output

![alt text](output_images/output1.png)
