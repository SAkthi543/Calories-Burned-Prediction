from datetime import datetime


####################################################
# Current Timestamp
####################################################

def get_timestamp():

    return datetime.now().strftime(

        "%Y-%m-%d %H:%M:%S"

    )