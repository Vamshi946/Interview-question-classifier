import csv

data = {
    "Python": [
        "What is Python?",
        "Explain Python decorators",
        "What are Python generators?",
        "Explain list comprehension",
        "What is a Python lambda function?",
        "Explain Python inheritance",
        "What is polymorphism in Python?",
        "What are Python dictionaries?",
        "Explain Python exception handling",
        "What is a Python iterator?",
        "Explain Python multiprocessing",
        "What is multithreading in Python?",
        "Explain Python async await",
        "What are Python modules?",
        "Explain Python packages",
        "What is the Python GIL?",
        "Explain Python memory management",
        "What is a Python class?",
        "Explain Python objects",
        "What is Python recursion?",
        "Explain Python file handling",
        "What are Python tuples?",
        "Explain Python sets",
        "What is Python slicing?",
        "Explain Python context managers"
    ],

    "Machine Learning": [
        "What is machine learning?",
        "Explain supervised learning",
        "What is unsupervised learning?",
        "Explain reinforcement learning",
        "What is linear regression?",
        "Explain logistic regression",
        "What is gradient descent?",
        "Explain model overfitting",
        "What is underfitting?",
        "Explain bias variance tradeoff",
        "What is feature engineering?",
        "Explain feature scaling",
        "What is cross validation?",
        "Explain decision trees",
        "What is random forest?",
        "Explain support vector machines",
        "What is K means clustering?",
        "Explain model accuracy",
        "What is precision and recall?",
        "Explain confusion matrix",
        "What is hyperparameter tuning?",
        "Explain regularization",
        "What is model training?",
        "Explain train test split",
        "What is classification in machine learning?"
    ],

    "GenAI": [
        "What is generative AI?",
        "Explain retrieval augmented generation",
        "What is RAG?",
        "Explain vector embeddings",
        "What is prompt engineering?",
        "Explain large language models",
        "What is an LLM?",
        "Explain transformer architecture",
        "What is attention mechanism?",
        "Explain self attention",
        "What is tokenization?",
        "Explain fine tuning",
        "What is LoRA?",
        "Explain QLoRA",
        "What is LangChain?",
        "Explain LangGraph",
        "What is an AI agent?",
        "Explain agentic AI",
        "What is a vector database?",
        "Explain semantic search",
        "What is hallucination in LLMs?",
        "Explain embedding models",
        "What is context window?",
        "Explain temperature in LLMs",
        "What is an LLM inference?"
    ],

    "DSA": [
        "What is a linked list?",
        "Explain binary search",
        "What is a stack?",
        "Explain queue data structure",
        "What is an array?",
        "Explain binary trees",
        "What is a binary search tree?",
        "Explain graph traversal",
        "What is BFS?",
        "Explain DFS",
        "What is dynamic programming?",
        "Explain recursion in algorithms",
        "What is a hash table?",
        "Explain sorting algorithms",
        "What is merge sort?",
        "Explain quick sort",
        "What is a heap?",
        "Explain priority queue",
        "What is time complexity?",
        "Explain space complexity",
        "What is Big O notation?",
        "Explain sliding window algorithm",
        "What is two pointer technique?",
        "Explain greedy algorithms",
        "What is a trie data structure?"
    ]
}

with open("data/questions.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow(["question", "category"])

    for category, questions in data.items():
        for question in questions:
            writer.writerow([question, category])

print("Dataset created successfully!")
print("Total questions:", sum(len(q) for q in data.values()))
