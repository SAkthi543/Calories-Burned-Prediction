import time

from src.logger import logger


####################################################
# Request Logging Middleware
####################################################

async def log_requests(request, call_next):

    logger.info(

        f"Request Started : {request.method} {request.url}"

    )

    start_time = time.time()

    response = await call_next(request)

    process_time = time.time() - start_time

    logger.info(

        f"Completed in {process_time:.4f} seconds"

    )

    response.headers["X-Process-Time"] = str(

        round(process_time, 4)

    )

    return response