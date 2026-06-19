import os

import uvicorn
from pyngrok import ngrok

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    port = settings.port

    ngrok_token = os.environ.get("NGROK_AUTHTOKEN")
    if ngrok_token:
        ngrok.set_auth_token(ngrok_token)
    else:
        print("WARNING: NGROK_AUTHTOKEN is not set. The tunnel may fail or be rate limited.")

    tunnel = ngrok.connect(port, "http")
    public_url = tunnel.public_url.rstrip("/")

    print("=" * 70)
    print("Chamaliya backend is starting")
    print(f"Local API   : http://127.0.0.1:{port}")
    print(f"Public API  : {public_url}")
    print(f"Health      : {public_url}/api/health")
    print(f"Model load  : POST {public_url}/api/model/load")
    print(f"Chat        : POST {public_url}/api/chat")
    print("=" * 70)

    uvicorn.run("app.main:app", host=settings.host, port=port, reload=False)


if __name__ == "__main__":
    main()
