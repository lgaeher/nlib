CC := g++

CFLAGS := -Inlib_include/ `pkg-config --cflags glib-2.0` `xml2-config --cflags`
LIBS := -lgslcblas -lgsl -lgslcblas -Lnlib_lib/ -lnlib `pkg-config --libs glib-2.0` `xml2-config --libs` 

main: main.o
	$(CC) -o $@ main.o $(CFLAGS) $(LIBS)

main.o: main.c
	$(CC) -c $< -o $@ $(CFLAGS)

.PHONY: clean

clean: 
	rm -f main.o
