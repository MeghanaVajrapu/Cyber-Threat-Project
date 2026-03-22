from flask import Flask

def create_app():
    app = Flask(__name__)
    app.secret_key = 'super_secret_key_for_dev_only' # Required for flash messages
    
    from .routes import bp
    app.register_blueprint(bp)
    
    return app
