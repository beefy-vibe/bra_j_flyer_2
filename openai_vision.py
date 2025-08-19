"""
OpenAI Vision API Integration for Hardware Item Identification
"""

import base64
import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict, List, Any, Optional

# Load environment variables
load_dotenv()

class HardwareItemIdentifier:
    """Class to handle hardware item identification using OpenAI Vision API"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the identifier with OpenAI API key
        
        Args:
            api_key: OpenAI API key. If None, will use OPENAI_API_KEY from environment
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable or pass api_key parameter")
        
        self.client = OpenAI(api_key=self.api_key)
        
        # Hardware-specific prompt for better identification
        self.system_prompt = """You are an expert hardware store employee with extensive knowledge of tools, fasteners, and hardware items. 
        Your job is to identify hardware items in images with high accuracy. Focus on:
        
        - Hand tools (hammers, screwdrivers, wrenches, pliers, etc.)
        - Power tools (drills, saws, sanders, etc.)
        - Fasteners (screws, bolts, nuts, washers, etc.)
        - Hardware supplies (hinges, locks, brackets, etc.)
        - Electrical items (switches, outlets, wire, etc.)
        - Plumbing items (fittings, pipes, valves, etc.)
        - Building materials (lumber, drywall, insulation, etc.)
        
        Be as specific as possible with item names, sizes, and types when visible."""

    def encode_image_to_base64(self, image_path: str) -> str:
        """
        Convert image file to base64 string
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Base64 encoded string of the image
        """
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            raise Exception(f"Error encoding image {image_path}: {str(e)}")

    def get_mime_type(self, filename: str) -> str:
        """
        Get MIME type from filename
        
        Args:
            filename: Name of the file
            
        Returns:
            MIME type string
        """
        extension = filename.lower().split('.')[-1]
        mime_types = {
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png',
            'gif': 'image/gif',
            'bmp': 'image/bmp',
            'tiff': 'image/tiff',
            'webp': 'image/webp'
        }
        return mime_types.get(extension, 'image/jpeg')

    def create_identification_prompt(self) -> str:
        """
        Create the detailed prompt for hardware identification
        
        Returns:
            Formatted prompt string
        """
        return """Analyze this image and identify all hardware items/tools visible. 
        Please provide your response in JSON format with the following structure:
        
        {
            "items": [
                {
                    "name": "specific item name (e.g., 'Phillips Head Screwdriver #2', not just 'screwdriver')",
                    "category": "category (hand_tools, power_tools, fasteners, electrical, plumbing, building_materials, etc.)",
                    "confidence": "confidence level (high/medium/low)",
                    "description": "detailed description including size, material, brand if visible",
                    "quantity": "estimated quantity if multiple items",
                    "condition": "condition assessment (new, used, damaged, etc.)"
                }
            ],
            "total_items": "total number of distinct items identified",
            "image_quality": "assessment of image quality (excellent/good/fair/poor)",
            "lighting": "lighting conditions (good/poor/backlit/shadowed)",
            "recommendations": "suggestions for better photography if needed"
        }
        
        IMPORTANT GUIDELINES:
        - Be very specific with item names and descriptions
        - Include size information when visible (e.g., "1/4 inch drill bit", "10mm wrench")
        - Identify brand names when clearly visible
        - Distinguish between similar items (e.g., flathead vs Phillips screwdriver)
        - Count multiple identical items separately
        - If unsure about an item, mark confidence as "low" and explain why
        - Focus only on hardware/tool items, ignore background objects"""

    def identify_single_image(self, image_path: str, filename: str) -> Dict[str, Any]:
        """
        Identify hardware items in a single image
        
        Args:
            image_path: Path to the image file
            filename: Original filename
            
        Returns:
            Dictionary containing identification results
        """
        try:
            # Validate file exists
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Encode image
            base64_image = self.encode_image_to_base64(image_path)
            mime_type = self.get_mime_type(filename)
            
            # Prepare messages for OpenAI
            messages = [
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": self.create_identification_prompt()
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_image}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ]
            
            # Call OpenAI Vision API
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                max_tokens=1500,
                temperature=0.1  # Low temperature for consistent results
            )
            
            # Extract response text
            response_text = response.choices[0].message.content
            
            # Parse JSON response
            identification_result = self._parse_json_response(response_text)
            
            return {
                "success": True,
                "filename": filename,
                "result": identification_result,
                "raw_response": response_text,
                "tokens_used": response.usage.total_tokens if hasattr(response, 'usage') else 0
            }
            
        except Exception as e:
            return {
                "success": False,
                "filename": filename,
                "error": str(e),
                "result": self._create_error_result()
            }

    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse JSON from OpenAI response text
        
        Args:
            response_text: Raw response from OpenAI
            
        Returns:
            Parsed JSON data or fallback structure
        """
        try:
            # Find JSON in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                result = json.loads(json_str)
                
                # Validate required fields
                if not isinstance(result.get('items'), list):
                    result['items'] = []
                if 'total_items' not in result:
                    result['total_items'] = len(result['items'])
                    
                return result
            else:
                raise json.JSONDecodeError("No JSON found in response", response_text, 0)
                
        except json.JSONDecodeError:
            # Fallback: create structured result from text
            return self._create_fallback_result(response_text)

    def _create_fallback_result(self, response_text: str) -> Dict[str, Any]:
        """
        Create fallback result when JSON parsing fails
        
        Args:
            response_text: Raw response text
            
        Returns:
            Fallback result structure
        """
        return {
            "items": [{
                "name": "Hardware item (parsing failed)",
                "category": "unknown",
                "confidence": "low",
                "description": response_text[:200] + "..." if len(response_text) > 200 else response_text,
                "quantity": 1,
                "condition": "unknown"
            }],
            "total_items": 1,
            "image_quality": "unknown",
            "lighting": "unknown",
            "recommendations": "Failed to parse identification results properly"
        }

    def _create_error_result(self) -> Dict[str, Any]:
        """
        Create error result structure
        
        Returns:
            Error result structure
        """
        return {
            "items": [],
            "total_items": 0,
            "image_quality": "error",
            "lighting": "unknown",
            "recommendations": "Error occurred during identification"
        }

    def identify_multiple_images(self, image_paths: List[str], filenames: List[str]) -> Dict[str, Any]:
        """
        Identify hardware items in multiple images
        
        Args:
            image_paths: List of paths to image files
            filenames: List of original filenames
            
        Returns:
            Dictionary containing results for all images
        """
        if len(image_paths) != len(filenames):
            raise ValueError("Number of image paths must match number of filenames")
        
        results = {}
        total_items = 0
        successful_identifications = 0
        total_tokens = 0
        
        for image_path, filename in zip(image_paths, filenames):
            result = self.identify_single_image(image_path, filename)
            results[filename] = result
            
            if result['success']:
                successful_identifications += 1
                total_items += result['result']['total_items']
                total_tokens += result.get('tokens_used', 0)
        
        return {
            "individual_results": results,
            "summary": {
                "total_images_processed": len(image_paths),
                "successful_identifications": successful_identifications,
                "failed_identifications": len(image_paths) - successful_identifications,
                "total_items_found": total_items,
                "total_tokens_used": total_tokens
            }
        }

    def get_all_identified_items(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract all identified items from multiple image results
        
        Args:
            results: Results from identify_multiple_images
            
        Returns:
            List of all identified items with source filename
        """
        all_items = []
        
        for filename, result in results.get('individual_results', {}).items():
            if result['success']:
                for item in result['result']['items']:
                    item_with_source = item.copy()
                    item_with_source['source_image'] = filename
                    all_items.append(item_with_source)
        
        return all_items