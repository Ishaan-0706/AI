use ndarray::Array2;
use transformers::embeddings::Embeddings;
use transformers::positional_encoding::PositionalEncoding;

fn main() {
    let weights = Array2::from_shape_vec(
        (3, 4),
        vec![
            0.1, 0.2, 0.3, 0.4,
            0.5, 0.6, 0.7, 0.8,
            0.9, 0.1, 0.2, 0.3,
        ],
    ).unwrap();

    let embedding = Embeddings::new(3, 4, weights);

    let token_ids = vec![0, 1, 2];

    let output = embedding.lookup(&token_ids);

    let positional_encoding = PositionalEncoding::new(3, 4);
    let positional_vectors = positional_encoding.get_encoding(token_ids.len());
    let final_output = &output + &positional_vectors;
    println!("Positional encoding:\n{}", positional_vectors);

    println!("Embedding output:\n{}", final_output);
    println!("Shape: {:?}", final_output.dim());
}