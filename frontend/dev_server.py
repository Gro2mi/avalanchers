import http.server
import mimetypes
import os
import shutil
import socket
import ssl
import subprocess

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/wasm", ".wasm")

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data", exist_ok=True)
src_root = os.path.join("..", "data", "avaframe")
dst_root = os.path.join("data", "avaframe")

# Copy files from src_root to dst_root, but do not overwrite existing files.
for root, dirs, files in os.walk(src_root):
    rel_root = os.path.relpath(root, src_root)
    target_root = os.path.join(dst_root, rel_root) if rel_root != "." else dst_root
    os.makedirs(target_root, exist_ok=True)
    for f in files:
        src_path = os.path.join(root, f)
        dst_path = os.path.join(target_root, f)
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.connect(("8.8.8.8", 80))
ip = s.getsockname()[0]
s.close()

certfile = "server-cert.pem"
keyfile = "server-key.pem"
if not os.path.exists(certfile) or not os.path.exists(keyfile):
    command = [
        "openssl",
        "req",
        "-new",
        "-x509",
        "-keyout",
        keyfile,
        "-out",
        certfile,
        "-days",
        "365",
        "-nodes",
        "-subj",
        "/C=US/ST=State/L=City/O=Organization/OU=Unit/CN=localhost",
    ]

    print("Creating a self-signed certificate")
    result = subprocess.run(command, capture_output=True, text=True, check=False)


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Set cache-control headers to disable caching
        self.send_header(
            "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0"
        )
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


# Set the server's address and port
server_address = (
    "",
    443,
)  # Empty string means it will listen on all available interfaces, port 4443

# Create the server
httpd = http.server.HTTPServer(server_address, NoCacheHandler)

# Create an SSLContext
context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
context.load_cert_chain(certfile=certfile, keyfile=keyfile)

# Wrap the server's socket with the SSL context
httpd.socket = context.wrap_socket(httpd.socket, server_side=True)

# Start the server
print("Open https://" + ip + "/index.html?debug=vscode")

httpd.serve_forever()
