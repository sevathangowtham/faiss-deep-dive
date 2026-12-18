import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


vectors = np.array([
    [1.0, 1.0],
    [1.2, 0.9],
    [8.0, 8.0],
    [8.1, 7.8],
    [4.0, 4.0],
], dtype="float32")

dim = vectors.shape[1]
print(dim)

#Create the index with IndexFlatL2

index = faiss.IndexFlatL2(dim)
print("Vectors stored before add():", index.ntotal) 

#we need this to check how big each vector.


# stored vetor with add ()
index.add(vectors)
print("Vectors stored after add():", index.ntotal)

# Query with search()
# this one will take the my query input give back nearest neighbours.

query = np.array([[1.0 , 1.1]], dtype= 'float32')

k = 2
distence , ids = index.search(query,2 )

print(distence, ids)

#read the result and tell what tehy mean.
distence, ids = index.search(query, 10)

for dist, i in zip(distence[0], ids[0]):
    if i == -1:
        continue
    print("id:", i, "| vector:", vectors[i], "| distance:", round(float(dist), 2))

threshold = 1.0
best_dist = distence[0][0]
if best_dist < threshold:
    print("Good match: id", ids[0][0])
else:
    print("No good match found")

# the real semantic earch 
faq = [
    "How do I reset my password?",
    "What is your refund policy for cancelled orders?",
    "How can I track my package delivery?",
    "Do you offer discounts for students?",
    "How do I update my credit card details?",
    "Can I change my delivery address after ordering?",
    "any query you can reach out sevathangowtham@gmail.com"
]

model = SentenceTransformer("all-MiniLM-L6-v2")

faq_vecs = model.encode(faq).astype("float32")

index = faiss.IndexFlatL2(faq_vecs.shape[1])
index.add(faq_vecs)

user_question = "can i get uspport mail"
q_vec = model.encode([user_question]).astype("float32")

distances, ids = index.search(q_vec, 3)

for dist, i in zip(distances[0], ids[0]):
    print(f"id {i} | {faq[i]}  distance {dist:.3f}")