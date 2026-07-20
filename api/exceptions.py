from fastapi import Request
from fastapi.responses import JSONResponse

from src.logger import logger


####################################################
# Global Exception Handler
####################################################

async def global_exception_handler(
    request: Request,
    exc: Exception
):

    logger.exception(
        f"Unhandled Exception: {str(exc)}"
    )

    return JSONResponse(

        status_code=500,

        content={

            "success": False,

            "message": "Internal Server Error",

            "error": str(exc)

        }

    )