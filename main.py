import io, json, numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from PIL import Image
import torch, torchvision.transforms as transforms
from torchvision import models
from sklearn.ensemble import IsolationForest
import replicate, os

app = FastAPI(title='CAFSA-X API')
app.add_middleware(CORSMiddleware, allow_origins=['*'],
    allow_credentials=True, allow_methods=['*'], allow_headers=['*'])

# --- Design Agent (MobileNetV2 CNN) [1][2] ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cnn_model = models.mobilenet_v2(pretrained=True).eval().to(device)
transform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])])

def design_agent(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    t = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        f = cnn_model(t)
    return float(np.clip(1/(1+np.exp(-(torch.mean(f).item()-0.5)*2)),0,1))

# --- Cultural Agent (BERT NLP placeholder) ---
def cultural_agent(prompt):
    return min(0.9, max(0.3, len(prompt)/100))

# --- Supplier Database & Scoring ---
SUPPLIERS_DB = [
  {'id':1,'name':'Radiance Garments','region':'Bangladesh',
   'city':'Dhaka','email':'radiance@garments.com',
   'reliability':0.92,'delivery':0.88,'price':0.90,'product_price':45.0},
  {'id':2,'name':'Bengal Textile Hub','region':'Bangladesh',
   'city':'Chittagong','email':'bengal@textile.com',
   'reliability':0.78,'delivery':0.75,'price':0.85,'product_price':38.0},
]
def supplier_score(s):
    return 0.4*s['reliability'] + 0.3*s['delivery'] + 0.3*s['price']

# --- Fraud Agent (Isolation Forest) ---
fraud_model = IsolationForest(contamination=0.1, random_state=42)
fraud_model.fit(np.random.rand(100, 5))
def fraud_agent(supplier_id):
    f = np.array([[np.random.rand(), supplier_id%10,
                   np.random.rand(), np.random.rand(), np.random.rand()]])
    a = fraud_model.decision_function(f)[0]
    return max(0.0, min(1.0, 1.0 - (a + 0.5) / 1.5))

# --- User Agent (Cosine Similarity) ---
def user_agent(u_emb, p_emb):
    if u_emb is None: return 0.5
    sim = np.dot(u_emb, p_emb)/(np.linalg.norm(u_emb)*np.linalg.norm(p_emb))
    return float((sim + 1) / 2)

# --- Blockchain Agent [5] ---
def blockchain_agent(supplier_id):
    return 0.85 + (supplier_id * 0.02) % 0.1

# --- Cost Agent ---
def cost_agent(M, L, D_log, Cf):
    return M + L + D_log + Cf

# --- Kruskal's MST Routing Agent [4] ---
class DSU:
    def __init__(self, n): self.parent = list(range(n))
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry: return False
        self.parent[ry] = rx; return True

def kruskal_mst(nodes, edges):
    dsu, mst, total = DSU(len(nodes)), [], 0.0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        if dsu.union(u, v):
            mst.append((u, v, w)); total += w
    return mst, total

# --- Decision Agent ---
def decision_agent(D,C,S,F,U,B, weights=[0.2,0.2,0.2,0.1,0.15,0.15]):
    T = weights[0]*D+weights[1]*C+weights[2]*S-weights[3]*F+weights[4]*U+weights[5]*B
    return float(np.clip(T, 0, 1))

# --- Generative Agent (Stable Diffusion via Replicate) [3] ---
def generate_design(prompt):
    token = os.environ.get('REPLICATE_API_TOKEN','')
    if not token: return 'https://placehold.co/600x400?text=Requires+API+Key'
    client = replicate.Client(api_token=token)
    output = client.run('stability-ai/stable-diffusion:db21e45d',
                        input={'prompt': prompt, 'num_outputs': 1})
    return output[0]