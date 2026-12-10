use std::collections::HashMap;

pub struct Tokenizer{
    vocabulary: HashMap<String, usize>
}
impl Tokenizer {
    pub fn new() -> Self{
        Self{
            vocabulary: HashMap::new()
        }
    }
    pub fn add_word(&mut self , word : &str) -> usize{
        let token_id = self.vocabulary.len();
        *self.vocabulary.entry(word.to_string()).or_insert(token_id)
    }
    pub fn encode(&mut self, text : &str) -> Vec<usize>{
        text.split_whitespace()
            .map(|word| self.add_word(word))
            .collect()
    }
    pub fn decode(&self , ids : &[usize]) -> Option<String> {
        let mut words = Vec::new();
        for &id in ids {
            let word = self.vocabulary
                       .iter()
                       .find(|&(_, &v)| v == id)
                       .map(|(k, _)| k.clone())?;
                       words.push(word);
        }
        Some(words.join(" "))
    }
}