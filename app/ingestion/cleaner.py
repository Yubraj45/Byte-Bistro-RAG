# we need clearner to remove unnecessary spaces or any other noises in our data / handbook 

import re # helps us to search , match , extract , split , and replace text using specific patterns



def clean_text(text : str) -> str:
    
    #normalizing the line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    
    #Removing leading and trailing whitespace from each line
    text = "\n".join(line.strip() for line in text.splitlines())
    
    #Removing multiple consecutive spaces and replacing them with a single space
    text = re.sub(r'\s+', ' ', text)
    
    #Removing white space at the beginning and end of the entire text
    text = text.strip()
    return text