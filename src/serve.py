"""Optional local server; the final assessed release runs on AWS."""
from .service import create_app
from .config import MODEL
if __name__ == '__main__':
    import os,uvicorn
    uvicorn.run(create_app(MODEL),host='0.0.0.0',port=int(os.environ.get('PORT','8000')))
