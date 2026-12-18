import numpy as np
import faiss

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

k = 3
distence , ids = index.search(query,2 )

print(distence, ids)