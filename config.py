import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

DB_NAME="School"
COLLECTION_NAME="Students"

def get_collection():
    uri = os.getenv("MONGO_URI")
    client = MongoClient(uri)
    return client[DB_NAME][COLLECTION_NAME]