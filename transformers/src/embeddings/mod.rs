use ndarray::Array2;
pub struct Embeddings {
    embeddings : Array2<f32>, //embedding matrix
    vocab_size : usize,  // numeber of tokens
    embedding_dim : usize, //size of the vector for each token
}
impl Embeddings {
    pub fn new(
        vocab_size: usize,
        embedding_dim: usize,
        weights : Array2<f32>
    ) -> Self{
        assert_eq!(weights.dim() , (vocab_size , embedding_dim));
        Self{
            embeddings : weights,
            vocab_size,
            embedding_dim,
        }
    }
    pub fn lookup(&self , token_ids : &[usize]) -> Array2<f32>{   
        // initilize with zero and size(num_tokens , embedding_dim)
        let mut output = Array2::<f32>::zeros((token_ids.len() , self.embedding_dim));
        //iterates over the token ids and a number to them like ( 1 -> "hello" , 2 -> "world" , 4 -> "how")
        // &token_id copies the value of the token id at that position
        for (i , &token_id) in token_ids.iter().enumerate(){
            assert!(token_id < self.vocab_size);
            //row_mut() gets the mutable reference of the row at position i in output 
            // .assign() copies the values from the row at position token_id in embeddings
            output.row_mut(i).assign(&self.embeddings.row(token_id));
            // .row(token_id) gets the immutable reference of the row at position token_id in embeddings
            //at last overall means copies the embedding vecotr for token_id into row i of output
        }
        output
    }
}