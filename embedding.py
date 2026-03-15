import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import LlamaCppEmbeddings
from langchain_community.embeddings import GPT4AllEmbeddings


load_dotenv()

def get_embedding():
    # embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    # embeddings = LlamaCppEmbeddings(model_path="/path/to/model")
    embeddings = GPT4AllEmbeddings()
    return embeddings

if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import PCA
    from gensim.models import KeyedVectors
    
    sentences = [
        "The Chinese subject includes reading comprehension and writing tests",
        "The English subject tests students' listening, speaking, reading, and writing abilities",
        "The Mathematics exam includes multiple choice and calculation questions",
        "The Science subject tests physics, chemistry, biology, and earth science",
        "The Social Studies subject includes history, geography, and civics",
        "Both mathematics and science require calculation skills",
        "Candidates can choose to take either the science or social studies subject",
        "Advanced Subjects Test scores are converted from subject grades to point scores"
    ]
    
    embeddings = get_embedding()
    similarities = []
    
    for i in range(len(sentences)):
        for j in range(i+1, len(sentences)):
            emb1 = embeddings.embed_query(sentences[i])
            emb2 = embeddings.embed_query(sentences[j])
            similarity = cosine_similarity([emb1], [emb2])[0][0]
            similarities.append((sentences[i], sentences[j], similarity))

    print("Semantic Similarity Test:")        
    for s1, s2, sim in sorted(similarities, key=lambda x: x[2], reverse=True):
        print(f"{s1} and {s2} cosine similarity: {sim:.3f}")
        
    # 2. Vector Arithmetic Test
    print("\nVector Arithmetic Test:")

    king = np.array(embeddings.embed_query("Mathematics"))
    man = np.array(embeddings.embed_query("Algebra"))
    woman = np.array(embeddings.embed_query("Geometry"))
    queen = king - man + woman

    most_similar = None
    max_similarity = -1
    for sent in sentences:
        similarity = cosine_similarity([embeddings.embed_query(sent)], [queen])[0][0]
        if similarity > max_similarity:
            most_similar = sent
            max_similarity = similarity

    print(f"'Mathematics' - 'Algebra' + 'Geometry' ≈ '{most_similar}', cosine similarity: {max_similarity:.3f}")

    # 3. Downstream Task Performance Test (text classification example)
    print("\nDownstream Task Performance Test:")
    vectorizer = TfidfVectorizer(tokenizer=lambda x: x.split())

    def preprocess(text):
        return ' '.join([str(v) for v in embeddings.embed_query(text)])

    X = vectorizer.fit_transform([preprocess(text) for text in sentences])  
    print(f"TF-IDF vector dimensions: {X.shape[1]}")

    # 4. Discrimination Ability Test
    print("\nDiscrimination Ability Test:")
    print("Cosine Similarity:")
    print("'The Chinese subject includes reading comprehension and writing tests' vs 'The English subject tests students listening speaking reading and writing abilities': ", 
        cosine_similarity([embeddings.embed_query("The Chinese subject includes reading comprehension and writing tests")], 
                            [embeddings.embed_query("The English subject tests students listening speaking reading and writing abilities")])[0][0])
    print("'The Chinese subject includes reading comprehension and writing tests' vs 'The English subject includes reading comprehension and writing tests': ",
        cosine_similarity([embeddings.embed_query("The Chinese subject includes reading comprehension and writing tests")],
                            [embeddings.embed_query("The English subject includes reading comprehension and writing tests")])[0][0])
                            
    # 5. OOV Word Performance Test
    print("\nOOV Word Performance Test:")
    oov_word = "College Entrance Exam"
    print(f"OOV word '{oov_word}' embedding: {embeddings.embed_query(oov_word)}")

    most_similar_to_oov = None
    max_similarity_to_oov = -1
    for sent in sentences:
        similarity = cosine_similarity([embeddings.embed_query(sent)], [embeddings.embed_query(oov_word)])[0][0]
        if similarity > max_similarity_to_oov:
            most_similar_to_oov = sent
            max_similarity_to_oov = similarity
    
    print(f"Most similar sentence to OOV word '{oov_word}': '{most_similar_to_oov}', cosine similarity: {max_similarity_to_oov:.3f}")

    # 6. Dimension Interpretability Test - Visualization
    print("\nDimension Interpretability Test - Visualization:")
    embeddings_list = [embeddings.embed_query(sent) for sent in sentences]
    pca = PCA(n_components=2)
    embeddings_pca = pca.fit_transform(embeddings_list)

    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embeddings_pca[:, 0], y=embeddings_pca[:, 1], 
                    hue=sentences, palette="viridis", legend=False)
    for i in range(len(sentences)):
        plt.annotate(sentences[i], xy=(embeddings_pca[i, 0], embeddings_pca[i, 1]), xytext=(5, 2), 
                     textcoords='offset points', ha='right', va='bottom')
    plt.title("Embedding Visualization (PCA)")
    
    # Save the image to a file
    # plt.savefig("embedding_visualization.png")
    # print("Visualization saved as embedding_visualization.png")

    # 7. Stability Test
    print("\nStability Test:")
    emb1 = embeddings.embed_query("The Chinese subject includes reading comprehension and writing tests")
    emb2 = embeddings.embed_query("The Chinese subject includes reading comprehension and writing tests")
    stability = cosine_similarity([emb1], [emb2])[0][0]
    print(f"Embedding stability across multiple runs (cosine similarity): {stability:.3f}")
    
