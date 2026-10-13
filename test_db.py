from pymongo import MongoClient

URI = "mongodb+srv://672023242_db_user:ViXPGHDjqMupdWsr@cluster0.s2wbiir.mongodb.net/?retryWrites=true&w=majority"

try:
    client = MongoClient(URI)
    # Tes kirim perintah ping
    client.admin.command('ping')
    print("Koneksi ke MongoDB Atlas Berhasil!")
except Exception as e:
    print("Koneksi Gagal:", e)