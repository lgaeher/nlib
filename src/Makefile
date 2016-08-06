#compiler switch to compile with CUDA
COMPILE_WITH_CUDA ?= true
#compiler switch for double data with CUDA. If false, floats will be used
CUDA_DATA_DOUBLE ?= false

CC := g++
NVCC := nvcc
NVDC := g++

ODIR := obj
IDIR := ../include

CFLAGS := -I$(IDIR) `pkg-config --cflags glib-2.0` `xml2-config --cflags`
ifeq ($(COMPILE_WITH_CUDA),true)
	CFLAGS += -I/opt/cudnn/include -I/usr/local/cuda/include/
endif

CARGS := -m64 -DHAVE_INLINE -fPIC -ggdb 
NARGS := -m64 -DUSE_CUDNN -ccbin $(NVDC) -Xcompiler "-fPIC -ggdb" \
	 -gencode arch=compute_30,code=sm_30 \
	 -gencode arch=compute_35,code=sm_35 \
	 -gencode arch=compute_50,code=sm_50 \
	 -gencode arch=compute_52,code=sm_52 
#	 -gencode arch=compute_61,code=sm_61

ifeq ($(COMPILE_WITH_CUDA),true)
	CARGS += -DUSE_CUDNN 
endif

ifeq ($(CUDA_DATA_DOUBLE),true)
	CARGS += -DUSE_DOUBLE
	NARGS += -DUSE_DOUBLE
endif

LIBS := -lgslcblas `pkg-config --libs glib-2.0` `xml2-config --libs` -lgsl -lgslcblas
ifeq ($(COMPILE_WITH_CUDA),true)
	LIBS += -L/opt/cudnn/ -lcudnn -L/usr/local/cuda/lib64/ -lcublas -lcudart
endif

_DEPS := IDXInterface.h Math.h NLibDataset.h NLibError.h NLibLayer.h NLibMain.h NLibNetwork.h Util.h MathCuda.h NLibNetworkCommittee.h NLibModuleLoader.h
DEPS := $(_DEPS:%=$(IDIR)/%)

_OBJ := IDXInterface.o Math.o NLibDataset.o NLibError.o NLibLayer.o NLibNetwork.o Util.o NLibNetworkCommittee.o NLibModuleLoader.o
OBJ := $(_OBJ:%=$(ODIR)/%)

_COBJ := MathCuda.o
COBJ := $(_COBJ:%=$(ODIR)/%)

ifeq ($(COMPILE_WITH_CUDA),true)
	OBJ += $(COBJ) $(ODIR)/culinked.o
endif

all: libnlib.so mods

libnlib.so: $(OBJ)
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)

ifeq ($(COMPILE_WITH_CUDA),true)
$(ODIR)/%.o: %.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/culinked.o: $(COBJ)
	$(NVCC) $(NARGS) -dlink $(COBJ) -o $@
endif

$(ODIR)/%.o: %.c $(DEPS)
	$(CC) -c $< $(CARGS) -o $@ $(CFLAGS)

.PHONY: clean

mods: 
	export COMPILE_WITH_CUDA; 
	cd modules; make all

clean: 
	rm -f $(ODIR)/*.o
	cd modules; make clean
	
docs: 
	cd ..; doxygen
