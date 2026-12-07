from langchain_text_splitters import ( CharacterTextSplitter, RecursiveCharacterTextSplitter )

text="""
Artificial Intelligence is a field of computer science that focuses on creating machines capable of performing tasks that normally require human intelligence. These tasks include reasoning, problem-solving, learning, understanding language, and recognizing patterns.

Machine Learning is a subset of Artificial Intelligence. It enables computers to learn patterns from data instead of being explicitly programmed for every task. Machine learning algorithms use training data to identify patterns and make predictions or decisions.

Deep Learning is a subset of Machine Learning that uses neural networks with multiple layers. It is particularly useful for complex tasks such as image recognition, speech recognition, natural language processing, and autonomous driving.

Natural Language Processing, commonly known as NLP, enables computers to understand, process, and generate human language. Applications of NLP include chatbots, translation systems, sentiment analysis, text summarization, and voice assistants.

Large Language Models are AI models trained on large amounts of text data. They can generate text, answer questions, summarize documents, write code, and perform many language-related tasks. Examples include GPT models, Gemini, Claude, and Llama.

An embedding is a numerical representation of text, images, or other data. Embeddings represent semantic meaning in a vector format. Similar pieces of information generally have embeddings that are closer together in vector space.

Vector databases are designed to store and search vector embeddings efficiently. They support similarity search, which allows applications to retrieve information based on meaning rather than exact keyword matching. Examples include Qdrant, Pinecone, Chroma, and Weaviate.

Retrieval-Augmented Generation, or RAG, combines information retrieval with language generation. When a user asks a question, the system retrieves relevant information from a knowledge source and provides it to an LLM as context. The LLM then generates an answer based on the retrieved information.

Chunking is the process of splitting large documents into smaller pieces of text. These pieces are called chunks. Chunking improves retrieval accuracy because the system can retrieve specific sections of a document instead of an entire document.

Chunk overlap means repeating a portion of text between neighboring chunks. Overlap helps preserve context when important information is located near chunk boundaries. For example, a chunk may contain the final 50 characters of the previous chunk.

Cosine similarity measures how similar two vectors are based on the angle between them. It is commonly used in semantic search to compare a query embedding with document embeddings.

Qdrant is an open-source vector database used to store embeddings and perform similarity searches. It can store vectors along with payload metadata such as document text, source name, category, and user ID.

HNSW stands for Hierarchical Navigable Small World. It is an approximate nearest neighbor search algorithm that uses a graph structure to find similar vectors efficiently without comparing every vector in the database.

Filtering allows vector database searches to be restricted based on metadata conditions. For example, a search can retrieve only documents belonging to a particular user, category, date, or source.

Prompt engineering is the process of designing instructions for AI models to improve the quality, relevance, and consistency of their responses. Good prompts provide clear instructions, context, constraints, and expected output formats.

Tool calling allows an AI model to request the execution of external functions. For example, an AI assistant may request a weather function, calculator, database query, or web search. The application executes the requested function and returns the result to the model.

Streaming allows an AI response to be delivered gradually as it is generated instead of waiting for the complete response. Streaming improves the user experience in chat applications by displaying text immediately.

A chatbot is a software application that communicates with users through natural language. Modern AI chatbots can use language models, retrieval systems, tools, memory, and APIs to provide more useful responses.

Fine-tuning is the process of further training a pretrained model on a specific dataset. It can help adapt a model to particular tasks, formats, or behaviors. Fine-tuning is different from RAG because RAG retrieves external information at runtime instead of changing the model's weights.

An API is a mechanism that allows different software applications to communicate with each other. AI applications commonly use APIs to send prompts to language models and receive generated responses.

Python is a popular programming language for Artificial Intelligence, Machine Learning, Data Science, and automation. Libraries such as NumPy, Pandas, PyTorch, TensorFlow, and Sentence Transformers provide useful tools for AI development.
"""

# Fixed size chunking

fixed=CharacterTextSplitter(
    separator="",
    chunk_size=500,
    chunk_overlap=50
)

# print("=========== FIXED SIZE ============")
# for i, chunk in enumerate(fixed.split_text(text), 1):
#     print(f"\nChunk {i}: ")
#     print(chunk)
#     print("\n--------------------------------------------------------")


# Paragraph chunking

paragraph=CharacterTextSplitter(
    separator="\n\n",
    chunk_size=200,
    chunk_overlap=0
)

# print("=========== PARAGRAPH ============")
# for i, chunk in enumerate(paragraph.split_text(text), 1):
#     print(f"\nChunk {i}: ")
#     print(chunk)
#     print("\n--------------------------------------------------------")



# Recursive chunking

recursive=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

print("=========== RECURSIVE ============")
for i, chunk in enumerate(recursive.split_text(text), 1):
    print(f"\nChunk {i}: ")
    print(chunk)
    print("\n--------------------------------------------------------")

