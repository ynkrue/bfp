---
colorlinks: true
linkcolor: blue
urlcolor: blue
geometry: "margin=2cm"
fontsize: 12pt
---

# Structure Diagram


```{plantuml}
@startuml
left to right direction
package "Block"{
	struct Block1D<blocksize, TypeTensor>{
		--
		represents a block of blocksize elements of TypeTensor
	}
	struct Block2D<blocksize, TypeTensor>{
		--
		represents a block of blocksize x blocksize elements of TypeTensor
	}
    struct ScaledBlock1D<blocksize, TypeTensor, TypeScaling>{
		--
		represents a block of blocksize elements of TypeTensor
		scaled by a single factor of TypeScaling
		Not efficient in storage!
	}
	struct ScaledBlock2D<blocksize, TypeTensor, TypeScaling>{
		--
		represents a block of blocksize x blocksize elements of TypeTensor
		scaled by a single factor of TypeScaling
		Not efficient in storage!
	}
}
note bottom of Block
Maybe a block is only the collection of scalars, without scaling, 
as cuBLAS needs them to be stored seperately.
end note

package "LinearAlgebra"{
	struct Vector<size, blocksize, TypeTensor, TypeScaling>{
		--
	    Vector of length size, consisting of blocks 
	}
	struct Matrix<rows, cols, typeTensor, typeScaling>{
		--
	    Matrix of dimension rows x cols, consisting of blocks 
	}
}

note bottom of LinearAlgebra
Level where calculations are most accelerated using CUBLAS or BLAS
end note

package "Scalar"{
	struct Float8_E4M3{
		--
		Default FP8 type for single elements
	}
	
	struct Float32_E8M23{
		--
		Is default Float32, scaling factor for Cuda ComputeCapability 9.0
	    narrow-precision-data-types
	}
	
	struct Float8_E8M0 <<optional>>{
		--
		Scaling Factor for OCP MX Floats
	}
}


@enduml
```
