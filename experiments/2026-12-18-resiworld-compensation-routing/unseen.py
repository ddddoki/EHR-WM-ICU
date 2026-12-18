"""No model selection on these panels. One new time grid and one independent draw from the original grid."""
from panels import NEW,run
FINAL={'Y':(102120,1024,[(16,75),(23,88)]),'R':(102220,1024,[(10,45),(15,90)])}
if __name__=='__main__':
    NEW.clear();NEW.update(FINAL)
    run()
