#compiler switch to compile with CUDA
COMPILE_WITH_CUDA ?= true
#compiler switch for double data with CUDA. If false, floats will be used
CUDA_DATA_DOUBLE ?= false

CUDA_LAYER_USE_CUDNN_OVERRIDES ?= false

CC := g++
NVCC := nvcc
NVDC := g++

ODIR := obj
IDIR := ../../include

CFLAGS := -I$(IDIR) `pkg-config --cflags glib-2.0` `xml2-config --cflags`
ifeq ($(COMPILE_WITH_CUDA),true)
	CFLAGS += -I/opt/cudnn/include -I/usr/local/cuda/include/
endif

CARGS := -m64 -DHAVE_INLINE -fPIC -D_GLIB_TEST_OVERFLOW_FALLBACK -ggdb
NARGS := -m64 -DUSE_CUDNN -ccbin $(NVDC) -Xcompiler "-fPIC -ggdb" -D_GLIB_TEST_OVERFLOW_FALLBACK\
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
ifeq ($(CUDA_LAYER_USE_CUDNN_OVERRIDES),true)
	CARGS += -DCUDNN_OVERRIDE
	NARGS += -DCUDNN_OVERRIDE
endif

LIBS := -lgslcblas `pkg-config --libs glib-2.0` `xml2-config --libs` -lgsl -lgslcblas
ifeq ($(COMPILE_WITH_CUDA),true)
	LIBS += -L/opt/cudnn/ -lcudnn -L/usr/local/cuda/lib64/ -lcublas -lcudart
endif

_DEPS := IDXInterface.h Math.h NLibDataset.h NLibError.h NLibLayer.h NLibMain.h NLibNetwork.h Util.h MathCuda.h NLibNetworkCommittee.h NLibModuleLoader.h
DEPS := $(_DEPS:%=$(IDIR)/%)

OUT := NLibLayerFC.so NLibLayerConv.so NLibLayerPooling.so NLibCrossEntropyCost.so NLibLeakyReLuActivation.so\
NLibQuadraticCost.so NLibReLuActivation.so NLibSigmoidActivation.so NLibSoftmaxActivation.so  NLibSoftplusActivation.so

ifeq ($(COMPILE_WITH_CUDA),true)
OUT += NLibLayerFCCu.so NLibLayerConvCu.so NLibLayerPoolingCu.so NLibCrossEntropyCostCuda.so NLibLeakyReLuActivationCuda.so NLibQuadraticCostCuda.so NLibReLuActivationCuda.so\
NLibSigmoidActivationCuda.so NLibSoftmaxActivationCuda.so NLibSoftplusActivationCuda.so
endif

all: $(OUT)

ifeq ($(COMPILE_WITH_CUDA),true)
$(ODIR)/NLibCrossEntropyCostCuda.o: NLibCrossEntropyCostCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/NLibQuadraticCostCuda.o: NLibQuadraticCostCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/NLibReLuActivationCuda.o: NLibReLuActivationCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/NLibLeakyReLuActivationCuda.o: NLibLeakyReLuActivationCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/NLibSigmoidActivationCuda.o: NLibSigmoidActivationCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/NLibSoftmaxActivationCuda.o: NLibSoftmaxActivationCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)
$(ODIR)/NLibSoftplusActivationCuda.o: NLibSoftplusActivationCuda.cu $(DEPS)
	$(NVCC) --shared -dc $< $(NARGS) -o $@ $(CFLAGS)

$(ODIR)/NLibCrossEntropyCostCudaLinked.o: $(ODIR)/NLibCrossEntropyCostCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@
$(ODIR)/NLibQuadraticCostCudaLinked.o: $(ODIR)/NLibQuadraticCostCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@
$(ODIR)/NLibLeakyReLuActivationCudaLinked.o: $(ODIR)/NLibLeakyReLuActivationCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@
$(ODIR)/NLibReLuActivationCudaLinked.o: $(ODIR)/NLibReLuActivationCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@
$(ODIR)/NLibSigmoidActivationCudaLinked.o: $(ODIR)/NLibSigmoidActivationCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@
$(ODIR)/NLibSoftmaxActivationCudaLinked.o: $(ODIR)/NLibSoftmaxActivationCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@
$(ODIR)/NLibSoftplusActivationCudaLinked.o: $(ODIR)/NLibSoftplusActivationCuda.o
	$(NVCC) $(NARGS) -dlink $< -o $@

NLibCrossEntropyCostCuda.so: $(ODIR)/NLibCrossEntropyCostCuda.o $(ODIR)/NLibCrossEntropyCostCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
NLibQuadraticCostCuda.so: $(ODIR)/NLibQuadraticCostCuda.o $(ODIR)/NLibQuadraticCostCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
NLibReLuActivationCuda.so: $(ODIR)/NLibReLuActivationCuda.o $(ODIR)/NLibReLuActivationCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
NLibLeakyReLuActivationCuda.so: $(ODIR)/NLibLeakyReLuActivationCuda.o $(ODIR)/NLibLeakyReLuActivationCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
NLibSigmoidActivationCuda.so: $(ODIR)/NLibSigmoidActivationCuda.o $(ODIR)/NLibSigmoidActivationCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
NLibSoftmaxActivationCuda.so: $(ODIR)/NLibSoftmaxActivationCuda.o $(ODIR)/NLibSoftmaxActivationCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
NLibSoftplusActivationCuda.so: $(ODIR)/NLibSoftplusActivationCuda.o $(ODIR)/NLibSoftplusActivationCudaLinked.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)
endif

%.so: $(ODIR)/%.o
	g++ -shared -o $@ $^ $(CFLAGS) $(LIBS)

$(ODIR)/%.o: %.c $(DEPS)
	$(CC) -c $< $(CARGS) -o $@ $(CFLAGS)

.PHONY: clean
clean: 
	rm -f $(ODIR)/*.o
