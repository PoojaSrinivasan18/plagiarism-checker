#Create a synthetic dataset (for demo) to train a binary classifier.
import pandas as pd
from utils import calculate_cosine_similarity, intialize_vectorizer
from tqdm import tqdm
import joblib
all_documents=[]
dataset=[]
print("Loading training data")
# Simulated training data
with open("sample_data/train_snli.txt","r") as f:
    lines=f.readlines()
    for line in lines:
        text1,text2,label=line.split("\t")
        dataset.append((text1,text2,label))
        all_documents.append(text1)
        all_documents.append(text2)
print("Intializing Vectorizer")
vectorizer=intialize_vectorizer(all_documents)

# Compute similarity and label
rows = []
print("Starting Cleaning of data")
for original, submission, label in tqdm(dataset):
    sim = calculate_cosine_similarity(original, submission,vectorizer)
    rows.append([original, submission, sim, label])

df = pd.DataFrame(rows, columns=["Original", "Submission", "Similarity", "Label"])
df.to_csv("plagiarism_dataset1.csv", index=False)
joblib.dump(vectorizer, 'vectorizer_model.pkl')
