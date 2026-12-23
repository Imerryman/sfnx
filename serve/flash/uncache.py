"""uncache.py FILE ...: once an engine has read these files, gives their pages in the file cache back (posix_fadvise; needs no rights, changes no file).

Left there, they fill the memory beside an engine that has pinned its own. With 1 GB a socket really free the kernel tried to compact the rest without end, against
pinned pages, and interrupted every thread up to 3 million times a second: 8% of llama.cpp's time with one stream, 14 to 16% with several."""
import os, sys

for p in sys.argv[1:]:
    fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
