use ndarray::Array2;
pub struct PositionalEncoding{
    encoding: Array2<f32>,
    max_seq_len: usize,
    embedding_dim: usize,   
}
impl PositionalEncoding {
    pub fn new(max_seq_len: usize, embedding_dim: usize) -> Self {
        let mut encoding = Array2::<f32>::zeros((max_seq_len, embedding_dim));
        for pos in 0..max_seq_len {
            for i in (0..embedding_dim).step_by(2) {
                let exponent = (i) as f32 /(embedding_dim as f32); // 2i/d 
                let angle = (pos as f32) / 10000_f32.powf(exponent); // pos/(10000^2i/d)
                encoding[[pos, i]] = angle.sin();// For even indices sin(pos/10000^2i/d)
                if i + 1 < embedding_dim {
                    encoding[[pos,  i + 1]] = angle.cos();// For odd indices cos(pos/10000^2i+1/d)
                }
            }
        }
        Self {
            encoding,
            max_seq_len,
            embedding_dim,
        }
    }
    pub fn get_encoding(&self, seq_len: usize) -> Array2<f32> {
    assert!(seq_len <= self.max_seq_len);

    self.encoding.slice(
        ndarray::s![0..seq_len, ..]
    ).to_owned()
}
}