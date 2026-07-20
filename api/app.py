from fastapi import FastAPI

from api.routes import router as api_router

from api.monitoring import router as monitoring_router

from api.middleware import log_requests

from api.exceptions import global_exception_handler


####################################################
# Create Application
####################################################

app = FastAPI(

    title="Calories Burned Prediction API",

    description="Production AI API using FastAPI + MLflow",

    version="1.0.0"

)


####################################################
# Middleware
####################################################

app.middleware("http")(

    log_requests

)


####################################################
# Global Exception Handler
####################################################

app.add_exception_handler(

    Exception,

    global_exception_handler

)


####################################################
# Register Routes
####################################################

app.include_router(api_router)

app.include_router(monitoring_router)