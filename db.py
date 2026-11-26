import os
from pymongo import MongoClient, ASCENDING
from pymongo.errors import ServerSelectionTimeoutError

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")

try:
    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=5000
    )
    client.server_info()  # force connection check
except ServerSelectionTimeoutError:
    raise RuntimeError(" Unable to connect to MongoDB")

# Database
db = client["ivf_patient_chatbot"]

# Collections
users_collection = db["users"]
chats_collection = db["chats"]

# Indexes
users_collection.create_index(
    [("username", ASCENDING)],
    unique=True
)
