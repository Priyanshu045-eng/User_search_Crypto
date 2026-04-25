from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import motor.motor_asyncio
from bson import ObjectId
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="User Recommendation API (Domain + Mutual Friends)")

# ------------------- DB SETUP -------------------

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URI)
db = client["auth-db"]
users_collection = db.users

@app.on_event("startup")
async def startup_db():
    try:
        await client.admin.command("ping")
        print("✅ MongoDB Connected")
    except Exception as e:
        print("❌ MongoDB Error:", e)

# ------------------- MODELS -------------------

class UserRequest(BaseModel):
    user_id: str
    top_n: Optional[int] = None

class RecommendedUser(BaseModel):
    user_id: str
    name: Optional[str]
    domain: List[str]
    similarity: float
    mutual_friends: int
    score: float

class RecommendResponse(BaseModel):
    recommendations: Optional[List[RecommendedUser]] = None
    error: Optional[str] = None

# ------------------- CORE LOGIC -------------------

def clean_domain(domain_list):
    return [d.lower().strip() for d in domain_list if d.strip()]

def compute_skill_similarity(target_user, users):
    target_domain = clean_domain(target_user.get("domain", []))

    # filter users with valid domain
    valid_users = [u for u in users if u.get("domain")]

    if not target_domain or not valid_users:
        return [0] * len(users)

    target_text = " ".join(target_domain)

    corpus = [target_text] + [
        " ".join(clean_domain(u.get("domain", []))) for u in valid_users
    ]

    # prevent empty vocabulary error
    if all(not doc.strip() for doc in corpus):
        return [0] * len(users)

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(corpus)

    similarities = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()

    # map back to original users
    result = []
    j = 0
    for u in users:
        if u.get("domain"):
            result.append(similarities[j])
            j += 1
        else:
            result.append(0)

    return result


async def compute_mutual_friends(target_user, users_dict):
    target_friends = set(target_user.get("friends", []))
    mutual_counts = {}

    for friend_id in target_friends:
        friend = users_dict.get(friend_id)
        if not friend:
            continue

        for fof in friend.get("friends", []):
            if fof == str(target_user["_id"]) or fof in target_friends:
                continue

            mutual_counts[fof] = mutual_counts.get(fof, 0) + 1

    return mutual_counts

# ------------------- API -------------------

@app.post("/recommend_users/", response_model=RecommendResponse)
async def recommend_users(request: UserRequest):
    try:
        target_user = await users_collection.find_one(
            {"_id": ObjectId(request.user_id)}
        )

        if not target_user:
            return {"error": "User not found"}

        users = await users_collection.find({}).to_list(length=1000)

        # remove self
        users = [u for u in users if str(u["_id"]) != request.user_id]

        users_dict = {str(u["_id"]): u for u in users}

        # -------- DOMAIN SIMILARITY --------
        similarities = compute_skill_similarity(target_user, users)

        # -------- MUTUAL FRIENDS --------
        mutual_counts = await compute_mutual_friends(target_user, users_dict)
        max_mutual = max(mutual_counts.values()) if mutual_counts else 1

        recommendations = []

        for i, user in enumerate(users):
            user_id = str(user["_id"])

            skill_score = similarities[i]
            mutual_score = mutual_counts.get(user_id, 0) / max_mutual

            final_score = 0.7 * skill_score + 0.3 * mutual_score

            recommendations.append({
                "user_id": user_id,
                "name": user.get("name"),
                "domain": user.get("domain", []),
                "similarity": round(skill_score, 3),
                "mutual_friends": mutual_counts.get(user_id, 0),
                "score": round(final_score, 4)
            })

        # sort by score
        recommendations.sort(key=lambda x: x["score"], reverse=True)

        if request.top_n:
            return {"recommendations": recommendations[:request.top_n]}
        else:
            return {"recommendations": recommendations}

    except Exception as e:
        return {"error": str(e)}

# ------------------- HEALTH CHECK -------------------

@app.get("/")
def home():
    return {"message": "User Recommendation API Running 🚀"}